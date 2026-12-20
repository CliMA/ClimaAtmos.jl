import NVTX
import StaticArrays as SA
import ClimaComms

"""
    set_covariance_cache_and_cloud_fraction!(Y, p; refresh_hgrad::Bool = true)

Update the covariance cache and cloud fraction in a way that is consistent with
the coupling between cloud fraction, buoyancy gradient, and mixing length.

The buoyancy gradient depends on the cloud fraction, while the cloud fraction
depends on the covariance cache, whose mixing length depends on the buoyancy
gradient. This circular dependency is resolved by performing two Picard
iterations on cloud fraction and then applying a guarded Aitken Δ²
acceleration,

    cₐ = c₀ - (c₁ - c₀)^2 / (c₂ - 2c₁ + c₀),

where `c₀` is the initial cloud fraction, `c₁ = f(c₀)`, and `c₂ = f(c₁)`.

The accelerated update is only applied when the first two Picard increments
change sign, since in that case the Aitken value lies between the previously
computed iterates. Otherwise, the second Picard iterate is retained.

For the 1M and 2M schemes, a final update after the last covariance refresh
sets the SGS moments `ᶜsgs_moments` and the precipitation fraction
`ᶜprecip_frac`, and recomputes the cloud fraction with the cloud model
(`set_sgs_moments_and_cloud_fraction!` for a moist `QuadratureCloud`,
`set_cloud_fraction!` otherwise).

For reproducible restart, the initial cloud fraction is first recomputed using
`GridScaleCloud()` so that the starting iterate is deterministic.

When `refresh_hgrad` is `false` (mid-step refreshes inside
`step_column_physics!`), the lumped horizontal-gradient invariants `|∇ₕq_tot|²`,
`|∇ₕθ_li|²`, and `∇ₕθ_li · ∇ₕq_tot` reuse the DSSed fields stored in `p.scratch`
by `set_precomputed_quantities!` in `step_post_ark_physics!`.

Note: Vertical gradients (`ᶠ∂qt∂z`, `ᶠ∂θli∂z`) are always computed
from grid-mean variables. Ideally PrognosticEDMFX would use environmental
gradients since the covariances represent sub-grid fluctuations within the
environment, but this is a current approximation.
"""
function set_covariance_cache_and_cloud_fraction!(
    Y,
    p;
    refresh_hgrad::Bool = true,
)
    (; cloud_model, microphysics_model, turbconv_model) = p.atmos
    (; ᶜcloud_fraction) = p.precomputed
    (; ᶜbuoygrad, ᶜq_tot_nonneg) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)

    # Materialize the pointwise buoyancy-gradient chain-rule coefficients,
    # exact face gradients, and centered vertical gradients of (θ_li, q_tot)
    # once, and `ᶜθ_li` in `p.scratch.ᶜtemp_scalar` when the horizontal
    # gradient invariants are refreshed below.
    uses_hgrad =
        uses_covariances(p.atmos) &&
        !iszero(CAP.sgs_variance_horizontal_scale_factor(p.params))
    refresh = uses_hgrad && refresh_hgrad
    set_buoyancy_gradient_inputs!(Y, p, thermo_params, refresh)

    # Precompute horizontal gradient invariants once before the Picard loop:
    # they depend only on `(ᶜq_tot_nonneg, ᶜθ_li)`, which are fixed during
    # Picard, and are held fixed across column-physics substeps. The lumped
    # GLL{2} horizontal-gradient invariants `|∇ₕq_tot|²`, `|∇ₕθ_li|²`, and
    # `∇ₕθ_li · ∇ₕq_tot` are computed in one slab loop and then DSSed with one
    # halo exchange. The slab loop requests the shared memory of the `:medium`
    # level, which its lumped restrictions need, so that it is not first
    # compiled without it.
    if refresh
        ᶜθ_li = p.scratch.ᶜtemp_scalar
        (; ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq) = p.precomputed
        DataLayouts.foreach_slab(
            ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq, ᶜq_tot_nonneg, ᶜθ_li;
            shmem = Val(:medium),
        ) do ᶜinv_q, ᶜinv_θ, ᶜinv_θq, ᶜq, ᶜθ
            ᶜ∇q = @. gradₕ(ᶜq)
            ᶜ∇θ = @. gradₕ(ᶜθ)
            @. ᶜinv_q = lumpedₕ(norm_sqr(ᶜ∇q))
            @. ᶜinv_θ = lumpedₕ(norm_sqr(ᶜ∇θ))
            @. ᶜinv_θq = lumpedₕ(dot(Geometry.Contravariant12Vector(ᶜ∇θ), ᶜ∇q))
        end
        buffer = p.scratch.ᶜinvariants_dss_buffer
        isnothing(buffer) || Spaces.weighted_dss!(
            (ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq) => buffer,
        )
    end

    if p.atmos.numerics.reproducible_restart
        set_cloud_fraction!(Y, p, microphysics_model, GridScaleCloud())
    end

    # A moist `QuadratureCloud` under `PrognosticEDMFX` updates the covariance
    # cache, the Picard cloud fraction, and the SGS moments in one column sweep
    # that evaluates the environment state at each point, followed by the
    # precipitation-overlap sweep. Other configurations take the modular
    # Picard path below.
    fused = cloud_model isa QuadratureCloud && microphysics_model isa MoistMicrophysics
    is_edmf = turbconv_model isa PrognosticEDMFX
    if fused && is_edmf
        if uses_hgrad
            _set_covariance_cache_and_cloud_fraction_fused_edmf!(
                Y, p, thermo_params, Val(true),
            )
        else
            _set_covariance_cache_and_cloud_fraction_fused_edmf!(
                Y, p, thermo_params, Val(false),
            )
        end
        return nothing
    end

    env_state =
        fused ? cloud_env_state(Y, p, thermo_params, Val(false)) : nothing

    # Picard iterates: `c0` holds the initial cloud fraction, and the first
    # iterate stays in `ᶜcloud_fraction` until the Aitken step reads it.
    c0 = p.scratch.ᶜtemp_scalar_4
    @. c0 = ᶜcloud_fraction

    _picard_step!(Y, p, thermo_params, env_state, c0, Val(fused), Val(false))
    _picard_step!(Y, p, thermo_params, env_state, c0, Val(fused), Val(true))

    if !uses_covariances(p.atmos)
        @. ᶜbuoygrad = $(ᶜbuoyancy_gradient(p))
    end

    # Final post-Aitken covariance, then, for the 1M and 2M schemes, the SGS
    # moments, the cloud fraction, and the precipitation fraction. A moist
    # `QuadratureCloud` computes the cloud fraction consistently with the SGS
    # moments in one column loop. Other cloud models recompute their own cloud
    # fraction (only `MLCloud` depends on the final covariance), then refresh
    # the SGS moments and the precipitation fraction from it.
    set_covariance_cache!(Y, p, thermo_params; env_state)
    hasproperty(p.precomputed, :ᶜsgs_moments) || return nothing
    if fused
        set_sgs_moments_and_cloud_fraction!(Y, p, env_state)
        set_precip_fraction!(Y, p, env_state.ᶜq_precip)
    else
        set_cloud_fraction!(Y, p, microphysics_model, cloud_model)
        set_sgs_moments!(Y, p)
        set_precip_fraction!(Y, p)
    end
    return nothing
end

# One Picard step: fused buoygrad + covariance + l_mix + α, then the cloud
# fraction. The second step applies the Aitken acceleration.
function _picard_step!(
    Y,
    p,
    thermo_params,
    env_state,
    c0,
    ::Val{fused},
    ::Val{aitken},
) where {fused, aitken}
    (; cloud_model, microphysics_model) = p.atmos
    set_covariance_cache!(Y, p, thermo_params; env_state)
    if fused
        set_quadrature_cloud_fraction!(Y, p, env_state, c0, Val(aitken))
    else
        set_cloud_fraction!(
            Y,
            p,
            microphysics_model,
            cloud_model,
            aitken ? c0 : nothing,
        )
    end
    return nothing
end

"""
    _aitken_picard_helper(c0, c1, c2)

Guarded Aitken Δ² acceleration of the cloud-fraction Picard iterates,
`c_acc = c0 - (c1 - c0)^2 / (c2 - 2c1 + c0)`.

The accelerated value is used only when the two Picard increments change sign,
i.e. when the iterates oscillate about the fixed point and the Aitken value is
expected to lie between them, and when the denominator is above roundoff.
Otherwise the second Picard iterate `c2` is retained.

Called in the Aitken step of `set_covariance_cache_and_cloud_fraction!`, by
`set_quadrature_cloud_fraction!` and `set_ml_cloud_fraction!`.
"""
@inline function _aitken_picard_helper(c0, c1, c2)
    FT = typeof(c0)
    Δ1 = c1 - c0
    Δ2 = c2 - c1
    denom = c2 - 2c1 + c0
    tol = eps(FT)
    return ifelse(
        (Δ1 * Δ2 < zero(FT)) & (abs(denom) > tol),
        c0 - Δ1^2 / denom,
        c2,
    )
end

# ============================================================================
# Utility Functions
# ============================================================================

"""
    uses_covariances(atmos)

Whether SGS (co)variances of `(T, q_tot)` are needed by the configuration:
either the microphysics quadrature API, 1M/2M non-equilibrium microphysics,
or a `QuadratureCloud`/`MLCloud` model requires them. This is the single
source of truth shared by the two places that must agree on it: the
covariance-cache no-op guard (`set_covariance_cache!`) and the
`ᶜl_mix` caching in `set_explicit_precomputed_quantities!`. When `true`,
`ᶜl_mix` is materialized inside the covariance/cloud-fraction iteration and
the explicit stage skips its redundant recompute; when `false`, only the
explicit stage writes `ᶜl_mix`. The two must never disagree, or `ᶜl_mix`
would go stale (wrong physics) or be computed twice (wasteful).
"""
uses_covariances(atmos) =
    !isnothing(atmos.sgs_quadrature) ||
    atmos.microphysics_model isa
    Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M} ||
    atmos.cloud_model isa Union{QuadratureCloud, MLCloud}

"""
    materialized_mixing_length!(Y, p)

Materialize the SGS master mixing length into a center field and return it.
For an `AbstractEDMF` this writes the persistent `ᶜl_mix` cache; every
`AbstractEDMF` carries `Y.c.ρtke`, so `ᶜmixing_length` is well defined.
Otherwise it falls back to the grid-mean Smagorinsky-Lilly length, materialized
in `p.scratch.ᶜtemp_scalar` by `compute_gm_mixing_length`.
"""
function materialized_mixing_length!(Y, p)
    if p.atmos.turbconv_model isa AbstractEDMF
        ᶜl_mix = p.precomputed.ᶜl_mix
        ᶜl_mix .= ᶜmixing_length(Y, p)
        return ᶜl_mix
    else
        return compute_gm_mixing_length(Y, p)
    end
end

"""
    floor_velocity(Δx_h, w_ref, Δx_ref, p)

Velocity scale `w_min = w_ref (Δx_h / Δx_ref)^p` of the unresolved vertical
motions at the horizontal grid scale `Δx_h`. A single column has no
horizontal grid scale (`Δx_h = Inf`) and stands for a cell of the reference
size, so it gets `w_ref`.

The exponent follows from the spectral slope. For a field with spectrum
`E(k) ∝ k^(−s)`, the variance below the grid scale is
`∫_{k > 2π/Δ} E dk ∝ Δ^(s−1)`. The horizontal term of the covariance,
`ℓ_h² |∇_h ψ|²` with `ℓ_h ∝ Δ`, scales the same way by itself, because the
variance of the coarse-grained gradient is
`∫_{k < 2π/Δ} k² E dk ∝ Δ^(s−3)`; so its coefficient is independent of
resolution. The vertical term `ℓ_v² (∂_z ψ)²` does not: the vertical
gradient is a vertical coarse-graining and does not change with `Δx_h`, so
the growth `Δ^(s−1)` of the sub-cell variance must be carried by the
amplitude, `ℓ_v ∝ w_min ∝ Δx_h^((s−1)/2)`. A `−5/3` spectrum gives
`p = 1/3`; the default `p = 2/3`, from the within-cell variances of
kilometre-scale global simulations coarse-grained to 60, 120 and 240 km,
corresponds to an effective slope near `−7/3`, between the mesoscale `−5/3`
and the synoptic `−3`, which is where the spectra of temperature and
humidity lie at those scales.
"""
@inline function floor_velocity(Δx_h, w_ref, Δx_ref, p)
    Δx = ifelse(isfinite(Δx_h), Δx_h, Δx_ref)
    return w_ref * (Δx / Δx_ref)^p
end

"""
    floor_displacement_length(κ_b, N², τ_turb, τ_0, l_z, Δz)

Vertical displacement `√κ_b · min(1/N, τ_turb, τ_0)` of the unresolved
vertical motions with buoyancy-weighted kinetic energy `κ_b = c_b κ_min`,
capped by the wall distance `l_z` and by the cell depth `Δz`, over which the
gradients the displacement acts on are defined. The displacement lasts until
the parcel's vertical velocity decorrelates: in stably stratified air
(`N² > 0`) after a time `1/N`, when buoyancy stops it, which gives the
buoyancy scale `√κ_b / N` of the mixing length; after the Lagrangian time
scale of the turbulence `τ_turb = l_disp / √(c_b κ_iso / (2 c_σ))`
(`turbulent_lagrangian_time`, with `l_disp` the buoyancy-bounded mixing
length); or after the quiescent limit `τ_0`. Where the air is neutral or
unstable (`N² ≤ 0`) buoyancy imposes no limit and the displacement is
`√κ_b · min(τ_turb, τ_0)`, the limit the stable branch approaches as
`N² → 0⁺`, so the closure is continuous in `N²`. This is the vertical
dispersion of a stochastic Lagrangian model in stratified flow.

`l_b` is a displacement scale in the normalization of the mixing length,
`ℓ_v² = 2 c_σ l²`: with `κ_b = w_min² / (2 c_σ)` the physical standard
deviation of the displacement is `√(2 c_σ) l_b = w_min · min(1/N, τ_turb, τ_0)`.
The caps bound `l_b` in that normalization, so that `max(l_mix, l_b)` in
`displacement_length` compares like with like (the wall limit `κ z` of the
mixing length is in it too), and the physical displacement is bounded by
`√(2 c_σ)` times the cell depth and the wall distance. A cap on the standard
deviation is loose in any normalization, since the Gaussian tails extend
beyond it, and the calibrated `w_ref` and `τ_0` assume the caps as written.
"""
@inline function floor_displacement_length(κ_b, N², τ_turb, τ_0, l_z, Δz)
    FT = typeof(N²)
    l_cap = min(max(l_z, zero(FT)), Δz)
    τ_N = ifelse(N² > zero(FT), inv(sqrt(max(N², floatmin(FT)))), FT(Inf))
    τ = min(τ_0, τ_turb, τ_N)
    # Without a floor velocity (`κ_b = 0`) the displacement vanishes even where
    # every decorrelation time is infinite, where `0 * Inf` would be NaN.
    l_b = ifelse(κ_b > zero(FT), sqrt(max(κ_b, zero(FT))) * τ, zero(FT))
    return min(l_b, l_cap)
end

"""
    turbulent_lagrangian_time(l_mix, κ_b)

Lagrangian time scale `l_mix / √κ_b` of the turbulence, with buoyancy-weighted
vertical velocity variance `κ_b = c_b κ_iso / (2 c_σ)`; infinite where there is
no TKE (`κ_b ≤ 0`), so that it imposes no limit there. Where `l_mix` exceeds
the buoyancy scale `√κ_b / N`, `turbulent_lagrangian_time(l_disp, κ_b)`
approaches `1 / N`, matching the buoyancy period of `floor_displacement_length`.
"""
@inline function turbulent_lagrangian_time(l_mix, κ_b)
    FT = typeof(κ_b)
    return ifelse(
        κ_b > floatmin(FT),
        l_mix / sqrt(max(κ_b, floatmin(FT))),
        FT(Inf),
    )
end

"""
    buoyancy_bounded_mixing_length(l_mix, κ_b, N²)

Turbulent mixing length `l_mix` bounded smoothly by the buoyancy scale
`√(κ_b / N²)`, as the harmonic combination
`l_disp = l_mix / √(1 + N² l_mix² / κ_b)`, so that
`1/l_disp² = 1/l_mix² + N²/κ_b`, where `N² > 0` and `κ_b > 0`; elsewhere
`l_disp = l_mix`. With the vertical velocity variance
`κ_b = c_b κ_iso / (2 c_σ)` of the displacing eddies, the vertical
displacement variance `2 c_σ l_disp²` stays within the adiabatic buoyancy
excursion `c_b κ_iso / N²`. The same face-maximum dry `N²` as in
`floor_displacement_length` keeps that bound active in a cell adjacent to a
capping inversion, where the Van Leer harmonic-mean center gradient vanishes
on the neutral side of the cell.
"""
@inline function buoyancy_bounded_mixing_length(l_mix, κ_b, N²)
    FT = typeof(N²)
    return ifelse(
        (N² > zero(FT)) & (κ_b > floatmin(FT)),
        l_mix /
        sqrt(
            one(FT) +
            max(N², zero(FT)) * l_mix^2 / max(κ_b, floatmin(FT)),
        ),
        l_mix,
    )
end

"""
    displacement_length(l_mix, l_b, l_z)

Vertical displacement length `min(max(l_mix, l_b), l_z)`: the larger of the
buoyancy-bounded mixing length `l_mix` and the floor displacement scale `l_b`,
capped by the wall distance `l_z` since air cannot be displaced below the
ground. The cap, like `l_mix` and `l_b`, is in the normalization of the
mixing length, so the physical standard deviation `√(2 c_σ) l_d` of the
displacement is bounded by `√(2 c_σ) l_z` (see `floor_displacement_length`).
Using `max(l_mix, l_b)` avoids double-counting turbulent and floor
displacements in quadrature when both represent the vertical parcel excursion.

In the variance closure (`set_covariance_cache!`), `l_d` takes the maximum of
`l_disp` (the mixing length `l_mix` bounded by
`buoyancy_bounded_mixing_length` with `κ_b = c_b κ_iso / (2 c_σ)`) and the floor
displacement scale `floor_displacement_length`, evaluated with the face-maximum
dry buoyancy gradient `N²_disp` (the maximum of `dry_N²` over the two bounding
faces of each cell), with
`κ_min = w_min² / (2 c_σ c_b)`, the velocity scale `w_min` of the unresolved
vertical motions at the horizontal grid scale (`floor_velocity`;
`sgs_variance_vertical_velocity_floor`,
`sgs_variance_floor_reference_resolution`,
`sgs_variance_floor_resolution_exponent`) and the time over which their
displacement persists, the smallest of the buoyancy period `1/N_disp`, the
Lagrangian time scale of the turbulence `l_disp / √(c_b κ_iso / (2 c_σ))`
(`turbulent_lagrangian_time`, with `l_disp` the buoyancy-bounded mixing
length) and the quiescent limit `τ_0` (`sgs_variance_floor_time_scale`). In
neutral turbulent layers, `l_disp = l_mix` dominates and the vertical
displacement variance `2 c_σ l_d²` is `2 c_σ l_mix²` (the production–dissipation
balance), while in stably stratified layers `2 c_σ l_disp²` is smoothly bounded
by the adiabatic buoyancy excursion `c_b κ_iso / N²_disp`
(`buoyancy_bounded_mixing_length`). In stably stratified air without TKE,
`l_d = w_min / (√(2 c_σ) N_disp)`, so the vertical displacement variance
`2 c_σ l_d²` is `(w_min / N_disp)²`: the displacement of unresolved vertical
motions (gravity waves, mesoscale circulations) with velocity scale `w_min`,
which displace air without mixing it. Where the air is neutral or unstable
(`N²_disp ≤ 0`) buoyancy imposes no limit and the floor displacement is
`w_min min(τ_turb, τ_0) / √(2 c_σ)`, the limit of the stable branch as
`N²_disp → 0⁺`, so `l_d` is continuous in `N²_disp`. The cell-depth cap applies
to the floor scale only; `l_disp` keeps its own limits, so `l_d` exceeds the
cell depth wherever `l_disp` does. The two scales are combined via `max` and
bounded by the wall distance.
The floor is kept out of the mixing length itself, because the
surface-layer wall scale `l_W` of the mixing length vanishes with the
friction velocity and in a stable surface layer, which would collapse `l_d`
in the free troposphere. The floor enters the variance only, not `ᶜl_mix` or
the diffusivity.
"""
@inline displacement_length(l_mix, l_b, l_z) =
    min(max(l_mix, l_b), max(l_z, zero(l_z)))

"""
    displacement_covariance(ℓ_h², ℓ_v², inv_h, ∂ψ∂z, ∂φ∂z)

Covariance `ℓ_h² ∇_h ψ · ∇_h φ + ℓ_v² ∂_z ψ ∂_z φ` of two scalars under a
subgrid displacement with covariance `diag(ℓ_h², ℓ_h², ℓ_v²)`, from the
horizontal invariant `inv_h = ∇_h ψ · ∇_h φ` and the vertical gradients.
"""
@inline displacement_covariance(ℓ_h², ℓ_v², inv_h, ∂ψ∂z, ∂φ∂z) =
    ℓ_h² * inv_h + ℓ_v² * ∂ψ∂z * ∂φ∂z

"""
    displacement_curvature_coefficients(ℓ_v, χ, ∂q∂z, ∂θ∂z, ∂²q∂z², ∂²θ∂z²)

Coefficients `(lin, curv)` of the saturation excess of a parcel displaced
vertically by `δ = ℓ_v x`, `x` standard normal, to second order in `δ`,

    S = μ_S + lin x + ½ curv (x² − 1) + h,
    lin  = ℓ_v  (∂_z q_t − χ ∂_z θ_li),
    curv = ℓ_v² (∂_z² q_t − χ ∂_z² θ_li),

with `χ = r_{v,θ} γ ∂T/∂θ_li`, `γ = ∂q_sat/∂T`, the chain rule that maps the
potential-temperature profile to the saturation humidity the parcel meets at
the cell's pressure, with the `θ_li` displacement scaled by `r_{v,θ}` as in
`set_covariance_cache!`, and `h` the horizontal displacement part. The
quadratic term is centred so that the mean of `S` is `μ_S`; its variance
`lin²` is the vertical part of `σ_S²` of the linear closure.
"""
@inline function displacement_curvature_coefficients(
    ℓ_v, χ, ∂q∂z, ∂θ∂z, ∂²q∂z², ∂²θ∂z²,
)
    lin = ℓ_v * (∂q∂z - χ * ∂θ∂z)
    curv = ℓ_v^2 * (∂²q∂z² - χ * ∂²θ∂z²)
    return (; lin, curv)
end

"""
    sgs_correlation_Tq(T′T′, q′q′, T′q′, T, q_tot, fallback)

Diagnosed SGS T–q correlation `clamp(T′q′ / (√T′T′ √q′q′), -1, 1)` [-], or
`fallback` where either variance is at the round-off floor of its subdomain
mean, `q′q′ ≤ (ε q_tot)²` or `T′T′ ≤ (ε T)²` with `ε = eps(FT)`. The test is
relative, so it is independent of the units and magnitudes of the variables.
An absolute floor on `T′T′ q′q′` (such as `eps(FT)²`) would be crossed in the
dry upper troposphere, where `q_tot` and hence `q′q′` are small but well
resolved, and would replace a diagnosed (typically negative) correlation with
the prescribed value there.

In exact arithmetic the covariance comes from correlated displacements of
`θ_li` and `q_tot` whose cross-correlation lies in `[-1, 1]`
(`set_covariance_cache!`), so it satisfies the Cauchy-Schwarz inequality and
`|ρ| ≤ 1` by construction. The explicit clamp is a cheap safeguard against
Float32 roundoff at the Cauchy-Schwarz boundary (which can produce
`|ρ| = 1 + O(ε)` and feed NaN into downstream `√(1 − ρ²)` in the bivariate
quadrature) and a user-supplied `Tq_correlation_coefficient` outside `[-1, 1]`.
"""
@inline function sgs_correlation_Tq(T′T′, q′q′, T′q′, T, q_tot, fallback)
    FT = typeof(T′T′)
    vT = max(T′T′, zero(FT))
    vq = max(q′q′, zero(FT))
    resolved = (vT > (eps(FT) * T)^2) & (vq > (eps(FT) * q_tot)^2)
    # √ of each variance separately, so the denominator does not underflow
    # where q′q′ is tiny but well above its round-off floor.
    σ = sqrt(vT) * sqrt(vq)
    return ifelse(
        resolved & (σ > zero(FT)),
        clamp(T′q′ / max(σ, floatmin(FT)), -one(FT), one(FT)),
        fallback,
    )
end

@inline _disp_lin(d::NamedTuple) = d.lin
@inline _disp_lin(d::Real) = zero(d)
@inline _disp_curv(d::NamedTuple) = d.curv
@inline _disp_curv(d::Real) = zero(d)
@inline _1(t) = t[1]
@inline _2(t) = t[2]
@inline _3(t) = t[3]
@inline _4(t) = t[4]
@inline _5(t) = t[5]
@inline _6(t) = t[6]
@inline _7(t) = t[7]

# Compact `isbits` scalar bundle for the SGS covariance and variance-fidelity
# closures, shared by `set_covariance_cache!` and
# `CovCacheCloudFractionEDMFColumnSweep`.
struct _SGSCovScalars{FT}
    vkc::FT
    two_c_σ::FT
    sqrt_two_c_σ::FT
    r_v_θ::FT
    r_v_θ_sq::FT
    ℓ_h_q²::FT
    ℓ_h_θ²::FT
    ℓ_h_θq::FT
    κ_b_per_tke::FT
    c_b_κ_min::FT
    τ_0::FT
    r_max::FT
    corr_fallback::FT
    A::FT
    w_eq::FT
    q_min::FT
    c_d::FT
    c_trunc::FT
    Δx_h_filter::FT
    c_h::FT
    Π_lts0::FT
    ΔΠ_lts0::FT
    c_neq::FT
    c_neq_reg::FT
    Π_lts0_reg::FT
    ΔΠ_lts0_reg::FT
    grav::FT
end

# Shared parameter bundle for the SGS covariance and variance-fidelity closures,
# used by `set_covariance_cache!` and
# `_set_covariance_cache_and_cloud_fraction_fused_edmf!`.
function _sgs_covariance_params(Y, p, thermo_params)
    FT = eltype(p.params)
    turbconv_params = CAP.turbconv_params(p.params)
    sf_params = CAP.surface_fluxes_params(p.params)
    vkc = FT(CAP.von_karman_const(p.params))
    c_g = FT(CAP.sgs_variance_geometric_coeff(p.params))
    c_Δx = FT(CAP.sgs_variance_horizontal_scale_factor(p.params))
    r_Δx_θ = FT(CAP.sgs_variance_theta_horizontal_scale_ratio(p.params))
    r_v_θ = FT(CAP.sgs_variance_theta_vertical_scale_ratio(p.params))
    r_h_θq = FT(CAP.sgs_variance_horizontal_cross_correlation(p.params))
    Δx_h = FT(
        Spaces.node_horizontal_length_scale(
            Spaces.horizontal_space(axes(Y.c)),
        ),
    )
    ℓ_h_q² = c_g * (c_Δx * Δx_h)^2
    ℓ_h_θ² = r_Δx_θ^2 * ℓ_h_q²
    ℓ_h_θq = r_h_θq * r_Δx_θ * ℓ_h_q²
    c_σ = FT(CAP.diagnostic_covariance_coeff(p.params))
    two_c_σ = FT(2) * c_σ

    c_b = FT(CAP.static_stab_coeff(turbconv_params))
    κ_b_per_tke = c_b / two_c_σ
    Δx_h_filter = horizontal_filter_scale(axes(Y.c))
    w_min = floor_velocity(
        Δx_h_filter,
        FT(CAP.sgs_variance_vertical_velocity_floor(p.params)),
        FT(CAP.sgs_variance_floor_reference_resolution(p.params)),
        FT(CAP.sgs_variance_floor_resolution_exponent(p.params)),
    )
    τ_0 = FT(CAP.sgs_variance_floor_time_scale(p.params))
    κ_min = w_min^2 / (two_c_σ * c_b)
    c_b_κ_min = c_b * κ_min

    uses_1m_times =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
        CAP.sgs_cloud_species_constant_timescales(p.params) <= 0
    cov = _SGSCovScalars{FT}(
        vkc,
        two_c_σ,
        sqrt(two_c_σ),
        r_v_θ,
        r_v_θ^2,
        ℓ_h_q²,
        ℓ_h_θ²,
        ℓ_h_θq,
        κ_b_per_tke,
        c_b_κ_min,
        τ_0,
        FT(CAP.sgs_variance_max_rel_std(p.params)),
        FT(correlation_Tq(p.params)),
        FT(CAP.cloud_fraction_steepness_scale(p.params)),
        FT(CAP.sgs_fidelity_equilibrium_weight(p.params)),
        FT(TD.Parameters.q_min(thermo_params)),
        FT(tke_dissipation_coefficient(turbconv_params)),
        FT(equilibrium_condensate_truncation(p)),
        Δx_h_filter,
        FT(CAP.sgs_fidelity_horiz_atten(p.params)),
        FT(CAP.sgs_fidelity_horiz_lts_min(p.params)),
        FT(CAP.sgs_fidelity_horiz_lts_width(p.params)),
        FT(CAP.sgs_fidelity_horiz_noneq_relax(p.params)),
        FT(CAP.sgs_fidelity_inv_noneq_relax(p.params)),
        FT(CAP.sgs_fidelity_inv_noneq_lts_min(p.params)),
        FT(CAP.sgs_fidelity_inv_noneq_lts_width(p.params)),
        FT(TD.Parameters.grav(thermo_params)),
    )
    use_noneq_gate = CAP.sgs_fidelity_updraft_noneq_gate(p.params)
    use_horiz_updraft_gate = CAP.sgs_fidelity_horiz_updraft_gate(p.params)
    use_horiz_stratiform_weight =
        CAP.sgs_fidelity_horiz_stratiform_weight(p.params)
    return (;
        cov, turbconv_params, sf_params, c_Δx, uses_1m_times,
        use_noneq_gate, use_horiz_updraft_gate, use_horiz_stratiform_weight,
    )
end

# Per-cell EDMF master mixing length from buoyancy gradient and surface/TKE
# inputs, shared by `_set_covariance_cache_loop!` and `_cov_cache_scalar_step`.
@inline function _edmf_cell_lmix(
    turbconv_params,
    sf_params,
    vkc,
    ustar,
    z_k,
    z_sfc,
    Δ_f_k,
    sfc_tke,
    buoygrad,
    tke_k,
    L_mo,
    srn_k,
    scale_blending_method,
)
    prandtl = turbulent_prandtl_number(turbconv_params, buoygrad, srn_k)
    ml = mixing_length_lopez_gomez_2020(
        turbconv_params,
        sf_params,
        vkc,
        ustar,
        z_k,
        z_sfc,
        Δ_f_k,
        sfc_tke,
        buoygrad,
        tke_k,
        L_mo,
        srn_k,
        prandtl,
        scale_blending_method,
    )
    return get_mixing_length_field(ml, Val(:master))
end

# Per-cell SGS vertical displacement length `l_d`, shared by
# `_set_covariance_cache_loop!` and `_cov_cache_scalar_step`.
@inline function _sgs_displacement_length(
    l_mix_disp,
    κ_b_eff,
    N²_disp,
    c_b_κ_min,
    τ_0,
    z_agl,
    Δz_k,
    ::Val{HasTKE},
) where {HasTKE}
    FT = typeof(l_mix_disp)
    τ_turb = HasTKE ? turbulent_lagrangian_time(l_mix_disp, κ_b_eff) : FT(Inf)
    return displacement_length(
        l_mix_disp,
        floor_displacement_length(c_b_κ_min, N²_disp, τ_turb, τ_0, z_agl, Δz_k),
        z_agl,
    )
end

# Per-cell capped `T′q′` covariance of the diagnosed correlation: rescales
# `T′q′` by the same factor that caps `q′q′` at `(r_max * q_mean)^2`, preserving
# the correlation magnitude.
@inline function _sgs_capped_T′q′(
    ∂T_∂θ,
    ℓ_h_θq,
    ℓ_v_θq,
    inv_θq,
    ∂θ∂z,
    ∂q∂z,
    q′q′_raw,
    q_rel_cap²,
)
    FT = typeof(∂T_∂θ)
    tqp = ∂T_∂θ * displacement_covariance(ℓ_h_θq, ℓ_v_θq, inv_θq, ∂θ∂z, ∂q∂z)
    return tqp * sqrt(min(one(FT), q_rel_cap² / max(q′q′_raw, eps(FT)^2)))
end

# Dimensionless lower-tropospheric stability `Π_LTS = (θ_li(z_top) - θ_li,1) / θ_li,1`
# at `z_top = z_sfc + 0.35 H_sfc` using the environment state, written into the 2D
# center-level field `Π_lts_field`. Invoked only when `c_h > 0 && ΔΠ_0 > 0`.
function _compute_column_lts!(
    Π_lts_field,
    Y,
    p,
    thermo_params,
    ::Val{is_edmf},
    ::Val{is_noneq},
) where {is_edmf, is_noneq}
    (; ᶜp) = p.precomputed
    ᶜT_src = is_edmf ? p.precomputed.ᶜT⁰ : p.precomputed.ᶜT
    ᶜq_src = is_edmf ? p.precomputed.ᶜq_tot_nonneg⁰ : p.precomputed.ᶜq_tot_nonneg
    has_eq_cond =
        is_edmf ||
        (hasproperty(p.precomputed, :ᶜq_liq) && hasproperty(p.precomputed, :ᶜq_ice))
    ᶜql_src = is_edmf ? p.precomputed.ᶜq_liq⁰ : (has_eq_cond ? p.precomputed.ᶜq_liq : Y.c.ρ)
    ᶜqi_src = is_edmf ? p.precomputed.ᶜq_ice⁰ : (has_eq_cond ? p.precomputed.ᶜq_ice : Y.c.ρ)
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    turbconv_model = p.atmos.turbconv_model
    g = eltype(p.params)(TD.Parameters.grav(thermo_params))
    DataLayouts.foreach_column(
        Π_lts_field,
        Y.c,
        ᶜT_src,
        ᶜp,
        ᶜq_src,
        ᶜql_src,
        ᶜqi_src,
        ᶜz,
        z_sfc,
    ) do Π_col, Yc, T_col, p_col, q_col, ql_col, qi_col, z_col, zs_col
        Π_fv = Fields.field_values(Π_col)
        ρ_fv = Fields.field_values(Yc.ρ)
        T_fv = Fields.field_values(T_col)
        p_fv = Fields.field_values(p_col)
        q_fv = Fields.field_values(q_col)
        ql_fv = Fields.field_values(ql_col)
        qi_fv = Fields.field_values(qi_col)
        z_fv = Fields.field_values(z_col)
        sgs_fv = is_edmf ? Fields.field_values(Yc.sgsʲs) : ρ_fv
        ρql_fv = is_noneq ? Fields.field_values(Yc.ρq_lcl) : ρ_fv
        ρqi_fv = is_noneq ? Fields.field_values(Yc.ρq_icl) : ρ_fv
        z_s = @inbounds Fields.field_values(zs_col)[]
        FT = typeof(z_s)
        z_FT = zero(FT)
        eps_FT = eps(FT)
        fmin_FT = floatmin(FT)
        nc = Spaces.nlevels(axes(T_col))
        θ1 = z_FT
        θ_prev = z_FT
        z_prev = z_FT
        θ_top = z_FT
        z_target = z_FT
        found = false
        @inbounds for k in 1:nc
            found && break
            ρ_gm = FT(ρ_fv[k])
            T_k = FT(T_fv[k])
            p_k = max(FT(p_fv[k]), eps_FT)
            q_k = max(FT(q_fv[k]), z_FT)
            ql_eq = has_eq_cond ? max(FT(ql_fv[k]), z_FT) : z_FT
            qi_eq = has_eq_cond ? max(FT(qi_fv[k]), z_FT) : z_FT
            ρ_k = if is_edmf
                max(eps_FT, TD.air_density(thermo_params, T_k, p_k, q_k, ql_eq, qi_eq))
            else
                max(ρ_gm, eps_FT)
            end
            ql_k, qi_k = if is_noneq && is_edmf
                sgsʲs_k = sgs_fv[k]
                ρa0_k = ρa⁰(ρ_gm, sgsʲs_k, turbconv_model)
                w0 = sgs_weight_function(ρa0_k / ρ_gm, turbconv_model.a_half)
                (
                    max(
                        z_FT,
                        specific_env_value(
                            @name(q_lcl), ρql_fv[k], ρ_gm, sgsʲs_k, ρa0_k, w0,
                        ),
                    ),
                    max(
                        z_FT,
                        specific_env_value(
                            @name(q_icl), ρqi_fv[k], ρ_gm, sgsʲs_k, ρa0_k, w0,
                        ),
                    ),
                )
            elseif is_noneq
                (max(z_FT, FT(ρql_fv[k]) / ρ_k), max(z_FT, FT(ρqi_fv[k]) / ρ_k))
            else
                (ql_eq, qi_eq)
            end
            z_k = FT(z_fv[k])
            θ_k = TD.liquid_ice_pottemp(thermo_params, T_k, ρ_k, q_k, ql_k, qi_k)
            if k == 1
                θ1 = θ_k
                θ_prev = θ_k
                z_prev = z_k
                θ_top = θ_k
                H_sfc = p_k / (ρ_k * g)
                z_target = z_s + FT(0.35) * H_sfc
                found = z_k >= z_target
            elseif z_k >= z_target
                w = clamp((z_target - z_prev) / max(z_k - z_prev, fmin_FT), z_FT, one(FT))
                θ_top = θ_prev + w * (θ_k - θ_prev)
                found = true
            else
                θ_prev = θ_k
                z_prev = z_k
                θ_top = θ_k
            end
        end
        @inbounds Π_fv[] = (θ_top - θ1) / max(θ1, fmin_FT)
    end
    return nothing
end

"""
    set_covariance_cache!(Y, p, thermo_params; env_state = nothing)

Materializes T-based SGS covariances into cached fields for use by downstream
computations (SGS quadrature, cloud fraction). Populates
`p.precomputed.(ᶜT′T′, ᶜq′q′, ᶜcorr_Tq)`.

The covariance of `(θ_li, q_tot)` is that of a Gaussian subgrid displacement
acting on the resolved gradients (`displacement_covariance`), with moisture
horizontal scale `ℓ_{h,0}² = c_g (c_Δx Δx_h)²` from the horizontal grid scale,
moisture vertical displacement scale `ℓ_{v,0}² = 2 c_σ l_d²` from the
displacement length `l_d` (`displacement_length`),
potential-temperature scale ratios `r_{Δx,θ} = ℓ_{h,θ} / ℓ_{h,0}`
(`sgs_variance_theta_horizontal_scale_ratio`) and
`r_{v,θ} = ℓ_{v,θ} / ℓ_{v,0}` (`sgs_variance_theta_vertical_scale_ratio`), and
horizontal displacement cross-correlation `r_{h,θq}`
(`sgs_variance_horizontal_cross_correlation`); the vertical displacements of
the two scalars are perfectly correlated. The resulting `2 × 2` covariance is
positive semi-definite for `|r_{h,θq}| ≤ 1`, which `SGSQuadratureParameters`
enforces.

Each column is evaluated in one fused loop (`_set_covariance_cache_loop!`):

 1. The mixing length: under `AbstractEDMF`, `ᶜl_mix` is refreshed in the loop
    (with `ᶜbuoygrad` first); otherwise the grid-mean mixing length is passed
    in.
 2. The displacement length `l_d` (`displacement_length`) of the buoyancy-bounded
    mixing length (`buoyancy_bounded_mixing_length`; `l_mix` without TKE) and the
    floor displacement scale (`floor_displacement_length`), both with the
    face-maximum dry buoyancy gradient `N²_disp` of the two bounding faces.
 3. The θ→T Jacobian `∂T/∂θ_li` (`∂T_∂θ_li`) at the mean state of the domain
    that carries the SGS closure (`cloud_env_state`): the environment under
    `PrognosticEDMFX`, the grid mean otherwise. It converts the `θ_li` variance
    and covariance of the displacement closure to the `T` basis the quadrature
    samples.
 4. θ′θ′, q′q′ and, for the diagnosed correlation, θ′q′ from the displacement,
    transformed to T. The caller fills the horizontal gradient invariants of
    `q_tot`, `θ_li` and their cross term, which are zero when
    `sgs_variance_horizontal_scale_factor` is 0.
 5. With `sgs_variance_curvature`, the displacement coefficients `ᶜdisp_S`
    (`displacement_curvature_coefficients`) from `ℓ_v = √(2 c_σ) l_d`, the Van Leer
    centre gradients, and the second derivatives `(∂ψ∂z⁺ − ∂ψ∂z⁻) / Δz` of the two
    bounding face gradients `ᶠ∂qt∂z` and `ᶠ∂θli∂z`. The slope `∂q_sat/∂T` in
    `χ` is evaluated at the same mean state as the Jacobian. At the domain
    boundaries the adjacent interior face gradient stands in for the boundary
    face, so the curvature is zero in the bottom and top cells. `lin` uses the
    harmonic-mean-limited centre gradient that the covariance uses, so `lin²`
    stays the vertical part of `σ_S²`; the limiter zeros it in a cell whose two
    face gradients differ in sign, where `curv` is at its largest and the whole
    vertical effect is the bound of the quadratic.
 6. The closure-validity bound `σ_q ≤ sgs_variance_max_rel_std · q_mean`, with
    `q_mean` the total water of the same domain. The default ratio `0.5` keeps
    every quadrature node at non-negative total water. A wider Gaussian puts a
    node below zero; clamping that node adds water to the quadrature, and
    condensing it can drive the subdomain vapor negative. For the diagnosed
    correlation, the covariance is rescaled with the bound first, so the
    correlation is invariant under it.
 7. The T–q correlation `ᶜcorr_Tq` that the quadrature samples: the prescribed
    `Tq_correlation_coefficient` for `ConstantTqCorrelation`, and
    `T′q′ / √(T′T′ q′q′)` (`sgs_correlation_Tq`) for `DiagnosedTqCorrelation`,
    with the prescribed value where a variance is at the round-off floor of the
    subdomain mean `(T, q_mean)`.
 8. The variance fidelity `ᶜα` (`sgs_variance_fidelity`), at the state of the
    domain that carries the SGS closure, as in
    `set_sgs_moments_and_cloud_fraction!`: the environment for PrognosticEDMFX,
    the grid mean otherwise. `σ_S` is the Gaussian-linear estimate
    `σ_S² = σ_q² − 2γ Cov(T,q) + γ² σ_T²` with `γ = ∂q_vap_sat_∂T` at that state
    and the grid-mean variances and correlation; the downstream quadrature
    closures compute their own `σ_S`. The condensate relaxes toward the excess
    `q_tot − q_rai − q_sno − q_sat`, since rain and snow are not in equilibrium
    with vapor. The relaxation time of the Damköhler factor is
    `sgs_microphysics_relaxation_time`: the 1M process rates under the 1M
    scheme where `sgs_cloud_species_constant_timescales` is zero, the constant
    `condensation_evaporation_timescale` and `sublimation_deposition_timescale`
    otherwise. Without TKE, `TKE = 0` and `l_mix = 1 m`, so the Damköhler
    factor is 1; under 0M microphysics, `ᶜα = 1 / A`.
    With `sgs_variance_fidelity_model: updraft` (PrognosticEDMFX,
    non-equilibrium microphysics), the updraft rule with the same `σ_S` is then
    blended into `ᶜα` (`set_updraft_variance_fidelity!`).

Precomputed: the caller fills `ᶜhgrad_inv_q`, `ᶜhgrad_inv_θ`, and `ᶜhgrad_inv_θq`
in `p.precomputed` with the moisture, potential-temperature, and cross invariants.
`ᶜtemp_scalar`, `ᶜtemp_scalar_2`, and `ᶜtemp_scalar_3` hold the environment
density and cloud condensates, and `ᶜtemp_scalar_7` the precipitation, when they are
not fields already and `env_state` does not provide them.
"""
function set_covariance_cache!(
    Y,
    p,
    thermo_params;
    env_state = nothing,
)
    uses_covariances(p.atmos) || return nothing

    FT = eltype(p.params)
    diag_corr = p.atmos.tq_correlation_model isa DiagnosedTqCorrelation
    has_curvature = hasproperty(p.precomputed, :ᶜdisp_S)
    (;
        ᶜT′T′,
        ᶜq′q′,
        ᶜcorr_Tq,
        ᶠ∂θli∂z,
        ᶠ∂qt∂z,
        ᶜbuoygrad,
        ᶜbg_coeffs,
        ᶜcloud_fraction,
    ) = p.precomputed

    cp = _sgs_covariance_params(Y, p, thermo_params)

    # Filled by the caller (see set_covariance_cache_and_cloud_fraction!), or with
    # zeros here, so that the arguments of the column loop have the same types for
    # every c_Δx
    (; ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq) = p.precomputed
    ᶜinv_q, ᶜinv_θ, ᶜinv_θq = ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq
    if iszero(cp.c_Δx)
        @. ᶜinv_q = 0
        @. ᶜinv_θ = 0
        @. ᶜinv_θq = 0
    end

    turbconv_model = p.atmos.turbconv_model
    is_edmf = turbconv_model isa AbstractEDMF
    if !is_edmf
        # Refreshes `ᶜbuoygrad` (`blended_N²`) from the current cloud fraction.
        ᶜl_mix = compute_gm_mixing_length(Y, p)
    else
        ᶜl_mix = p.precomputed.ᶜl_mix
    end

    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜΔz = Fields.Δz_field(axes(Y.c))
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)

    has_tke = hasproperty(Y.c, :ρtke)
    is_0m = p.atmos.microphysics_model isa EquilibriumMicrophysics0M
    ᶜΔ_f = resolvability_filter_scale(axes(Y.c))
    scale_blending_method = is_edmf ? p.atmos.edmfx_model.scale_blending_method : nothing
    (; sfc_conditions, ᶜstrain_rate_norm, ᶜα) = p.precomputed
    ᶜdisp_S = has_curvature ? p.precomputed.ᶜdisp_S : ᶜcorr_Tq
    (zero_FT, one_FT) = (zero(FT), one(FT))

    # The mean state of the domain that carries the SGS closure
    # (`cloud_env_state`): the environment under `PrognosticEDMFX`, the grid
    # mean otherwise. The Jacobian, the curvature slope, the variance bound,
    # the correlation guard and the fidelity are all evaluated at this state.
    (; ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip) =
        isnothing(env_state) ?
        cloud_env_state(Y, p, thermo_params, Val(true)) : env_state
    ᶜenv_pack = @. lazy(
        tuple(
            ᶜρ_env, ᶜT_mean, ᶜq_mean - ᶜq_precip, ᶜq_lcl + ᶜq_icl, ᶜq_lcl, ᶜq_icl,
            ᶜq_mean,
        ),
    )
    ᶜinv_pack = @. lazy(tuple(ᶜinv_q, ᶜinv_θq, ᶜinv_θ))

    has_hgrad_s1 = !iszero(cp.c_Δx) && (cp.cov.c_h > zero_FT || cp.cov.c_neq > zero_FT)
    is_prognostic_edmf = turbconv_model isa PrognosticEDMFX
    use_updraft_α =
        p.atmos.sgs_variance_fidelity_model isa UpdraftVarianceFidelity &&
        is_prognostic_edmf &&
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics
    ᶜf_h = p.scratch.ᶜtemp_scalar_8
    has_inv_noneq =
        cp.cov.c_neq_reg > zero_FT && cp.cov.ΔΠ_lts0_reg > zero_FT
    has_lts = (has_hgrad_s1 && cp.cov.ΔΠ_lts0 > zero_FT) || has_inv_noneq
    if has_lts
        _compute_column_lts!(
            p.scratch.temp_field_level_4,
            Y,
            p,
            thermo_params,
            Val(is_edmf),
            Val(p.atmos.microphysics_model isa NonEquilibriumMicrophysics),
        )
    end
    ᶜΠ_lts = has_lts ? p.scratch.temp_field_level_4 : Fields.level(Y.c.ρ, 1)

    common_args = (
        Y, thermo_params,
        ᶜbuoygrad, ᶜl_mix, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜα, ᶜdisp_S, ᶜf_h,
        ᶜbg_coeffs, ᶜcloud_fraction, ᶠ∂θli∂z, ᶠ∂qt∂z,
        ᶜenv_pack, ᶜinv_pack,
        ᶜlg, ᶜΔz, z_sfc, ᶜΔ_f,
        sfc_conditions, ᶜstrain_rate_norm, p.precomputed.ᶜp, ᶜΠ_lts,
        cp.cov,
    )
    tail_args = (
        cp.turbconv_params, cp.sf_params, scale_blending_method,
        zero_FT, one_FT, cp.use_horiz_updraft_gate,
        cp.use_horiz_stratiform_weight,
        Val(is_edmf),
        Val(has_tke),
        Val(diag_corr),
        Val(has_curvature),
        Val(is_0m),
        Val(has_hgrad_s1),
        Val(use_updraft_α),
    )
    if cp.uses_1m_times
        τ_1m_params = CAP.microphysics_1m_params(p.params)
        _set_covariance_cache_loop!(common_args..., τ_1m_params, tail_args...)
    else
        τ_const_params = ConstantMicrophysicsTimescales(
            FT(CAP.condensation_evaporation_timescale(p.params)),
            FT(CAP.sublimation_deposition_timescale(p.params)),
        )
        _set_covariance_cache_loop!(common_args..., τ_const_params, tail_args...)
    end
    set_updraft_variance_fidelity!(
        p.atmos.sgs_variance_fidelity_model, turbconv_model,
        p.atmos.microphysics_model,
        Y, p, thermo_params, ᶜα, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜρ_env, ᶜT_mean,
        ᶜq_lcl, ᶜq_icl, cp.cov.w_eq, ᶜq_mean, ᶜq_precip;
        ᶜf_h = has_hgrad_s1 ? ᶜf_h : nothing,
        ᶜΠ_lts = has_lts ? ᶜΠ_lts : nothing,
    )
    return nothing
end

"""
    set_updraft_variance_fidelity!(
        fidelity_model, turbconv_model, microphysics_model,
        Y, p, thermo_params, ᶜα, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜρ_env, ᶜT_mean,
        ᶜq_lcl, ᶜq_icl, w_eq, ᶜq_mean, ᶜq_precip,
    )

With `UpdraftVarianceFidelity`, `PrognosticEDMFX` and non-equilibrium
microphysics, blend the updraft rule (`updraft_variance_fidelity`) into the
equilibrium variance fidelity `ᶜα`, with `σ_S` the linearized width
(`_sgs_linear_sigma_S`) at the environment state `(ᶜρ_env, ᶜT_mean)`, the
liquid fraction `λ_env` of the environment condensate `(ᶜq_lcl, ᶜq_icl)`, and
its non-equilibrium fraction `f_neq` (`env_detrained_condensate_fraction`)
against the equilibrium condensate `equilibrium_condensate` at the mean
saturation excess `μ_S = q_tot − q_precip − q_sat`, the same one as the
equilibrium rule and the environment autoconversion. When
`sgs_fidelity_updraft_coeff_stratiform >= 0` differs from
`sgs_fidelity_updraft_coeff`, the updraft coefficient blends between them via
`_updraft_fidelity_coeff` using the environment cloud condensate
`ᶜq_lcl + ᶜq_icl` and `ᶜT_mean`. Otherwise do nothing.
"""
set_updraft_variance_fidelity!(
    fidelity_model,
    turbconv_model,
    microphysics_model,
    args...;
    kwargs...,
) =
    nothing
function set_updraft_variance_fidelity!(
    ::UpdraftVarianceFidelity, ::PrognosticEDMFX,
    microphysics_model::NonEquilibriumMicrophysics,
    Y, p, thermo_params, ᶜα, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜρ_env, ᶜT_mean,
    ᶜq_lcl, ᶜq_icl, w_eq, ᶜq_mean, ᶜq_precip;
    ᶜf_h = nothing,
    ᶜΠ_lts = nothing,
)
    FT = eltype(p.params)
    c_u_conv = FT(CAP.sgs_fidelity_updraft_coeff(p.params))
    c_u_strat_raw = FT(CAP.sgs_fidelity_updraft_coeff_stratiform(p.params))
    c_u_strat = c_u_strat_raw >= zero(FT) ? c_u_strat_raw : c_u_conv
    α_min = FT(CAP.sgs_fidelity_updraft_min(p.params))
    α_max = inv(one(FT) - FT(w_eq))  # `Inf` for `w_eq = 1`
    σ_abs = FT(CAP.cloud_fraction_sigma_abs(p.params))
    use_noneq_gate = CAP.sgs_fidelity_updraft_noneq_gate(p.params)
    use_horiz_updraft_gate = CAP.sgs_fidelity_horiz_updraft_gate(p.params)
    use_horiz_stratiform_weight =
        CAP.sgs_fidelity_horiz_stratiform_weight(p.params)
    c_h = isnothing(ᶜf_h) ? zero(FT) : FT(CAP.sgs_fidelity_horiz_atten(p.params))
    c_neq = isnothing(ᶜf_h) ? zero(FT) : FT(CAP.sgs_fidelity_horiz_noneq_relax(p.params))
    has_hgrad_s1 = !isnothing(ᶜf_h) && (c_h > zero(FT) || c_neq > zero(FT))
    Π_lts0 = FT(CAP.sgs_fidelity_horiz_lts_min(p.params))
    ΔΠ_lts0 = FT(CAP.sgs_fidelity_horiz_lts_width(p.params))
    c_neq_reg = FT(CAP.sgs_fidelity_inv_noneq_relax(p.params))
    Π_lts0_reg = FT(CAP.sgs_fidelity_inv_noneq_lts_min(p.params))
    ΔΠ_lts0_reg = FT(CAP.sgs_fidelity_inv_noneq_lts_width(p.params))
    has_reg_s1 = c_neq_reg > zero(FT)
    φ_ref = FT(CAP.sgs_fidelity_updraft_share_ref(p.params))
    turbconv_params = CAP.turbconv_params(p.params)
    (; ᶜρʲs) = p.precomputed
    ᶜstateʲs = ᶜdraft_thermo_states(Y, p)
    ᶜsigma_S = @. lazy(
        _sgs_linear_sigma_S(thermo_params, ᶜρ_env, ᶜT_mean, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq),
    )
    ᶜmu_S = @. lazy(
        ᶜq_mean - ᶜq_precip -
        TD.q_vap_saturation(thermo_params, ᶜT_mean, ᶜρ_env),
    )
    ᶜλ_env = @. lazy(
        TD.liquid_fraction(
            thermo_params, ᶜT_mean, max(0, ᶜq_lcl), max(0, ᶜq_icl),
        ),
    )
    # The equilibrium condensate of the equilibrium rule; `ᶜsgs_moments`, whose
    # `λ_eq` is fitted to it, is computed after `ᶜα`.
    has_curvature = hasproperty(p.precomputed, :ᶜdisp_S)
    c_trunc = equilibrium_condensate_truncation(p.params, Val(has_curvature))
    zero_FT = zero(FT)
    ᶜq_c_eq =
        has_curvature ?
        (@. lazy(
            equilibrium_condensate(
                ᶜmu_S, ᶜsigma_S, p.precomputed.ᶜdisp_S.lin,
                p.precomputed.ᶜdisp_S.curv, c_trunc,
            ),
        )) :
        (@. lazy(
            equilibrium_condensate(ᶜmu_S, ᶜsigma_S, zero_FT, zero_FT, c_trunc),
        ))
    ᶜf_neq =
        use_noneq_gate ?
        (@. lazy(
            env_detrained_condensate_fraction(
                max(0, ᶜq_lcl) + max(0, ᶜq_icl), ᶜq_c_eq,
            ),
        )) :
        one(FT)
    if has_hgrad_s1 || has_reg_s1
        g = FT(TD.Parameters.grav(thermo_params))
        ᶜz = Fields.coordinate_field(Y.c).z
        z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
        ᶜΠ_5 = @. lazy(
            max(ᶜz - z_sfc, zero_FT) /
            max(p.precomputed.ᶜp / (ᶜρ_env * g), floatmin(FT)),
        )
        ᶜf_h_val = isnothing(ᶜf_h) ? zero_FT : ᶜf_h
        ᶜΠ_lts_val = isnothing(ᶜΠ_lts) ? zero_FT : ᶜΠ_lts
        T_warm_start = FT(CAP.sgs_fidelity_updraft_warm_ramp_start(p.params))
        T_warm_end = FT(CAP.sgs_fidelity_updraft_warm_ramp_end(p.params))
        inv_blend = CAP.sgs_fidelity_updraft_inv_blend(p.params) > zero(FT)
        ᶜq_c_env = @. lazy(max(0, ᶜq_lcl) + max(0, ᶜq_icl))
        @. ᶜα = updraft_state_variance_fidelity(
            ᶜα, Y.c.sgsʲs, ᶜρʲs, ᶜstateʲs,
            ᶜsigma_S, thermo_params, microphysics_model, turbconv_params, σ_abs,
            c_u_conv, α_min, α_max, ᶜλ_env, ᶜf_neq,
            c_u_strat, φ_ref, ᶜq_c_env, ᶜT_mean,
            T_warm_start, T_warm_end, inv_blend,
            c_h, ᶜf_h_val, ᶜΠ_lts_val, Π_lts0, ΔΠ_lts0, ᶜΠ_5,
            c_neq, use_horiz_updraft_gate, use_horiz_stratiform_weight,
            c_neq_reg, Π_lts0_reg, ΔΠ_lts0_reg,
        )
    elseif c_u_strat == c_u_conv
        @. ᶜα = updraft_state_variance_fidelity(
            ᶜα, Y.c.sgsʲs, ᶜρʲs, ᶜstateʲs,
            ᶜsigma_S, thermo_params, microphysics_model, turbconv_params, σ_abs,
            c_u_conv, α_min, α_max, ᶜλ_env, ᶜf_neq,
        )
    else
        T_warm_start = FT(CAP.sgs_fidelity_updraft_warm_ramp_start(p.params))
        T_warm_end = FT(CAP.sgs_fidelity_updraft_warm_ramp_end(p.params))
        inv_blend = CAP.sgs_fidelity_updraft_inv_blend(p.params) > zero(FT)
        ᶜq_c_env = @. lazy(max(0, ᶜq_lcl) + max(0, ᶜq_icl))
        @. ᶜα = updraft_state_variance_fidelity(
            ᶜα, Y.c.sgsʲs, ᶜρʲs, ᶜstateʲs,
            ᶜsigma_S, thermo_params, microphysics_model, turbconv_params, σ_abs,
            c_u_conv, α_min, α_max, ᶜλ_env, ᶜf_neq,
            c_u_strat, φ_ref, ᶜq_c_env, ᶜT_mean,
            T_warm_start, T_warm_end, inv_blend,
        )
    end
    return nothing
end

"""
    updraft_state_variance_fidelity(α, sgsʲs, ρʲs, stateʲs, args...)

`updraft_variance_fidelity` with the draft temperatures and specific humidities
taken from the draft thermodynamic states `stateʲs` (`ᶜdraft_thermo_states`), so
that each point evaluates the states once.
"""
@inline updraft_state_variance_fidelity(α, sgsʲs, ρʲs, stateʲs, args...) =
    updraft_variance_fidelity(
        α, sgsʲs, ρʲs, map(state -> state.T, stateʲs),
        map(state -> state.q_tot_nonneg, stateʲs), map(state -> state.q_liq, stateʲs),
        map(state -> state.q_ice, stateʲs), args...,
    )

function _set_covariance_cache_loop!(
    Y, thermo_params,
    ᶜbuoygrad, ᶜl_mix, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜα, ᶜdisp_S, ᶜf_h,
    ᶜbg_coeffs, ᶜcloud_fraction, ᶠ∂θli∂z, ᶠ∂qt∂z,
    ᶜenv_pack, ᶜinv_pack,
    ᶜlg, ᶜΔz, z_sfc, ᶜΔ_f,
    sfc_conditions, ᶜstrain_rate_norm, ᶜp, ᶜΠ_lts,
    cov::_SGSCovScalars,
    τ_mp_params,
    turbconv_params, sf_params, scale_blending_method,
    zero_FT, one_FT,
    use_horiz_updraft_gate::Bool,
    use_horiz_stratiform_weight::Bool,
    ::Val{is_edmf},
    ::Val{has_tke},
    ::Val{diag_corr},
    ::Val{has_curvature},
    ::Val{is_0m},
    ::Val{has_hgrad_s1},
    ::Val{use_updraft_α},
) where {
    is_edmf,
    has_tke,
    diag_corr,
    has_curvature,
    is_0m,
    has_hgrad_s1,
    use_updraft_α,
}
    (;
        vkc, two_c_σ, sqrt_two_c_σ, r_v_θ, r_v_θ_sq, ℓ_h_q², ℓ_h_θ², ℓ_h_θq,
        κ_b_per_tke, c_b_κ_min, τ_0, r_max, corr_fallback,
        A, w_eq, q_min, c_d, c_trunc, c_h, Π_lts0, ΔΠ_lts0, grav,
    ) = cov
    # (outputs in one container: a loop over more than 31 arguments would not infer)
    DataLayouts.foreach_column(
        (; ᶜbuoygrad, ᶜl_mix, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜα, ᶜdisp_S, ᶜf_h),
        Y.c, ᶜbg_coeffs, ᶜcloud_fraction, ᶠ∂θli∂z, ᶠ∂qt∂z,
        ᶜenv_pack, ᶜinv_pack,
        ᶜlg, ᶜΔz, z_sfc, ᶜΔ_f,
        sfc_conditions, ᶜstrain_rate_norm, ᶜp, ᶜΠ_lts,
        ; maxregs = Val(32),
    ) do (; ᶜbuoygrad, ᶜl_mix, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜα, ᶜdisp_S, ᶜf_h),
    Yc, ᶜbg_coeffs, ᶜcloud_fraction, ᶠ∂θli∂z, ᶠ∂qt∂z,
    ᶜenv_pack, ᶜinv_pack,
    ᶜlg, ᶜΔz, z_sfc, ᶜΔ_f,
    sfc_conditions, ᶜstrain_rate_norm, ᶜp, ᶜΠ_lts
        ᶜz = ᶜlg.coordinates.z
        ᶜtke = has_tke ? (@. lazy(specific(Yc.ρtke, Yc.ρ))) : zero_FT
        sfc_tke =
            has_tke ?
            (lazy.(specific.(Fields.level(Yc.ρtke, 1), Fields.level(Yc.ρ, 1)))) :
            zero_FT
        # Biased face-to-center operators that take the adjacent interior face
        # gradient at the bottom and top cells (as in `ᶜVanLeer_gradient`).
        nc = Spaces.nlevels(axes(ᶜcloud_fraction))
        ᶜθ_below = Operators.BottomBiasedF2C(
            bottom = Operators.SetValue(Fields.level(ᶠ∂θli∂z, 1 + Fields.half)),
        )
        ᶜθ_above = Operators.TopBiasedF2C(
            top = Operators.SetValue(Fields.level(ᶠ∂θli∂z, nc - Fields.half)),
        )
        ᶜq_below = Operators.BottomBiasedF2C(
            bottom = Operators.SetValue(Fields.level(ᶠ∂qt∂z, 1 + Fields.half)),
        )
        ᶜq_above = Operators.TopBiasedF2C(
            top = Operators.SetValue(Fields.level(ᶠ∂qt∂z, nc - Fields.half)),
        )
        # Van Leer centered gradients
        ᶜ∂θ∂z = @. harmonic_mean(ᶜθ_below(ᶠ∂θli∂z), ᶜθ_above(ᶠ∂θli∂z))
        ᶜ∂q∂z = @. harmonic_mean(ᶜq_below(ᶠ∂qt∂z), ᶜq_above(ᶠ∂qt∂z))
        if is_edmf
            @. ᶜbuoygrad = blended_N²(ᶜbg_coeffs, ᶜcloud_fraction, ᶜ∂θ∂z, ᶜ∂q∂z)
            @. ᶜl_mix = _edmf_cell_lmix(
                turbconv_params, sf_params, vkc, sfc_conditions.ustar,
                ᶜz, z_sfc, ᶜΔ_f, sfc_tke, ᶜbuoygrad, ᶜtke,
                sfc_conditions.obukhov_length, ᶜstrain_rate_norm,
                $(scale_blending_method),
            )
        end

        ᶜN²_disp = @. max(
            dry_N²(ᶜbg_coeffs, ᶜθ_below(ᶠ∂θli∂z), ᶜq_below(ᶠ∂qt∂z)),
            dry_N²(ᶜbg_coeffs, ᶜθ_above(ᶠ∂θli∂z), ᶜq_above(ᶠ∂qt∂z)),
        )
        ᶜκ_b_eff =
            has_tke ? (@. lazy(κ_b_per_tke * max(ᶜtke, zero_FT))) : zero_FT
        ᶜl_mix_disp =
            has_tke ?
            (@. buoyancy_bounded_mixing_length(ᶜl_mix, ᶜκ_b_eff, ᶜN²_disp)) :
            ᶜl_mix
        ᶜl_d = @. _sgs_displacement_length(
            ᶜl_mix_disp, ᶜκ_b_eff, ᶜN²_disp, c_b_κ_min, τ_0,
            ᶜz - z_sfc, ᶜΔz, $(Val(has_tke)),
        )

        ᶜℓ_v_q² = @. lazy(two_c_σ * ᶜl_d^2)
        ᶜℓ_v_θ² = @. lazy(r_v_θ_sq * ᶜℓ_v_q²)
        ᶜℓ_v_θq = @. lazy(r_v_θ * ᶜℓ_v_q²)

        # The Jacobian at the mean state of the domain that carries the SGS
        # closure, with its total water and cloud condensate.
        ᶜρ_mean = @. lazy(_1(ᶜenv_pack))
        ᶜT_mean = @. lazy(_2(ᶜenv_pack))
        ᶜq_mean = @. lazy(_7(ᶜenv_pack))
        ᶜθ_li_mean = @. lazy(
            TD.liquid_ice_pottemp(
                thermo_params, ᶜT_mean, ᶜρ_mean, ᶜq_mean, _5(ᶜenv_pack), _6(ᶜenv_pack),
            ),
        )
        ᶜ∂T_∂θ = @. ∂T_∂θ_li(
            thermo_params, ᶜT_mean, ᶜθ_li_mean, _5(ᶜenv_pack), _6(ᶜenv_pack),
            ᶜq_mean, ᶜρ_mean,
        )

        @. ᶜq′q′ = displacement_covariance(ℓ_h_q², ᶜℓ_v_q², _1(ᶜinv_pack), ᶜ∂q∂z, ᶜ∂q∂z)
        @. ᶜT′T′ =
            ᶜ∂T_∂θ^2 *
            displacement_covariance(ℓ_h_θ², ᶜℓ_v_θ², _3(ᶜinv_pack), ᶜ∂θ∂z, ᶜ∂θ∂z)
        # The Clausius–Clapeyron slope at the mean state
        ᶜγ =
            has_curvature || !is_0m || has_hgrad_s1 ?
            (@. TD.∂q_vap_sat_∂T(thermo_params, ᶜT_mean, ᶜρ_mean)) : zero_FT
        if has_curvature
            ᶜχ = @. lazy(r_v_θ * ᶜγ * ᶜ∂T_∂θ)
            @. ᶜdisp_S = displacement_curvature_coefficients(
                sqrt_two_c_σ * ᶜl_d,
                ᶜχ,
                ᶜ∂q∂z,
                ᶜ∂θ∂z,
                (ᶜq_above(ᶠ∂qt∂z) - ᶜq_below(ᶠ∂qt∂z)) / ᶜΔz,
                (ᶜθ_above(ᶠ∂θli∂z) - ᶜθ_below(ᶠ∂θli∂z)) / ᶜΔz,
            )
        end
        # The covariance of the diagnosed correlation is rescaled with the
        # unbounded variance, so `ᶜq′q′` is bounded only after the correlation
        # is computed.
        ᶜq′q′_max = @. lazy((r_max * ᶜq_mean)^2)
        if diag_corr
            ᶜT′q′ = @. lazy(
                _sgs_capped_T′q′(
                    ᶜ∂T_∂θ, ℓ_h_θq, ᶜℓ_v_θq, _2(ᶜinv_pack), ᶜ∂θ∂z, ᶜ∂q∂z,
                    ᶜq′q′, ᶜq′q′_max,
                ),
            )
            @. ᶜcorr_Tq = sgs_correlation_Tq(
                ᶜT′T′, min(ᶜq′q′, ᶜq′q′_max), ᶜT′q′, ᶜT_mean, ᶜq_mean, corr_fallback,
            )
        else
            @. ᶜcorr_Tq = corr_fallback
        end
        @. ᶜq′q′ = min(ᶜq′q′, ᶜq′q′_max)

        if is_0m
            @. ᶜα = one_FT / A
        else
            ᶜsigma_S = @. lazy(
                _sgs_linear_sigma_S_given_γ(
                    ᶜγ,
                    ᶜT′T′,
                    ᶜq′q′,
                    ᶜcorr_Tq,
                ),
            )
            ᶜmu_S = @. lazy(
                _3(ᶜenv_pack) -
                TD.q_vap_saturation(thermo_params, _2(ᶜenv_pack), _1(ᶜenv_pack)),
            )
            @. ᶜα = sgs_variance_fidelity(
                A,
                sgs_microphysics_relaxation_time(
                    τ_mp_params,
                    thermo_params,
                    _2(ᶜenv_pack),
                    _1(ᶜenv_pack),
                    _3(ᶜenv_pack),
                    _5(ᶜenv_pack),
                    _6(ᶜenv_pack),
                ),
                c_d,
                max(ᶜtke, zero_FT),
                has_tke && is_edmf ? ᶜl_mix_disp : one_FT,
                w_eq,
                _4(ᶜenv_pack),
                ᶜmu_S,
                ᶜsigma_S,
                q_min,
                has_curvature ? _disp_lin(ᶜdisp_S) : zero_FT,
                has_curvature ? _disp_curv(ᶜdisp_S) : zero_FT,
                c_trunc,
            )
        end
        if has_hgrad_s1
            ᶜsigma_S_h = is_0m ?
                (@. lazy(_sgs_linear_sigma_S_given_γ(ᶜγ, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq))) :
                (@. lazy(_sgs_linear_sigma_S_given_γ(ᶜγ, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq)))
            ᶜqq_raw_h = @. lazy(
                displacement_covariance(ℓ_h_q², ᶜℓ_v_q², _1(ᶜinv_pack), ᶜ∂q∂z, ᶜ∂q∂z),
            )
            ᶜf_h_lazy = @. lazy(
                _sgs_horiz_variance_share(
                    ℓ_h_q², ℓ_h_θ², ℓ_h_θq,
                    _1(ᶜinv_pack), _3(ᶜinv_pack), _2(ᶜinv_pack),
                    ᶜγ, ᶜ∂T_∂θ, ᶜqq_raw_h, ᶜq′q′_max,
                    ᶜsigma_S_h, diag_corr, corr_fallback,
                ),
            )
            if use_updraft_α
                @. ᶜf_h = ᶜf_h_lazy
            else
                ᶜλ_env_h = @. lazy(
                    TD.liquid_fraction(
                        thermo_params, _2(ᶜenv_pack),
                        max(zero_FT, _5(ᶜenv_pack)),
                        max(zero_FT, _6(ᶜenv_pack)),
                    ),
                )
                ᶜΠ_5_h = @. lazy(
                    max(ᶜz - z_sfc, zero_FT) /
                    max(ᶜp / (_1(ᶜenv_pack) * grav), floatmin(typeof(zero_FT))),
                )
                @. ᶜα = ᶜα * _sgs_horiz_fidelity_factor(
                    c_h, ᶜf_h_lazy, ᶜλ_env_h, one_FT,
                    ᶜΠ_lts, Π_lts0, ΔΠ_lts0, ᶜΠ_5_h,
                    use_horiz_updraft_gate, zero_FT,
                    use_horiz_stratiform_weight,
                )
            end
        end
    end
    return nothing
end

# Sums over the updrafts at one point of the fused EDMF sweep,
# `(Σ a f, Σ a⁺ f, Σ a⁺ q_c, Σ a⁺ f L, Σ a⁺)`, with `a` the raw area,
# `a⁺ = max(0, a)`, and the last four the terms of `_cloudy_updraft_terms`,
# which are zero without `use_updraft_α`.
@inline function _updraft_cf_and_fidelity_terms(
    ::Tuple{},
    Φ_k,
    p_k,
    T_min_sgs,
    thermo_params,
    microphysics_model,
    turbconv_params,
    σ_abs,
    ::Val,
)
    z_FT = zero(typeof(σ_abs))
    return (z_FT, z_FT, z_FT, z_FT, z_FT)
end

@inline function _updraft_cf_and_fidelity_terms(
    sgsʲs_k::Tuple,
    Φ_k,
    p_k,
    T_min_sgs,
    thermo_params,
    microphysics_model,
    turbconv_params,
    σ_abs,
    v_up_α::Val{use_updraft_α},
) where {use_updraft_α}
    z_FT = zero(typeof(σ_abs))
    sgsʲ = first(sgsʲs_k)
    cur = if iszero(sgsʲ.ρa)
        (z_FT, z_FT, z_FT, z_FT, z_FT)
    else
        stateʲ = draft_thermo_state(
            microphysics_model, sgsʲ, Φ_k, p_k, thermo_params, T_min_sgs,
        )
        a_raw = draft_area(sgsʲ.ρa, stateʲ.ρ)
        f = _updraft_state_cloud_fraction(
            thermo_params, stateʲ, stateʲ.ρ, sgsʲ, σ_abs, microphysics_model,
        )
        terms =
            use_updraft_α ? _cloudy_updraft_terms(sgsʲ, a_raw, f, turbconv_params) :
            (z_FT, z_FT, z_FT, z_FT)
        (a_raw * f, terms[1], terms[2], terms[3], terms[4])
    end
    rest = _updraft_cf_and_fidelity_terms(
        Base.tail(sgsʲs_k),
        Φ_k,
        p_k,
        T_min_sgs,
        thermo_params,
        microphysics_model,
        turbconv_params,
        σ_abs,
        v_up_α,
    )
    return (
        cur[1] + rest[1],
        cur[2] + rest[2],
        cur[3] + rest[3],
        cur[4] + rest[4],
        cur[5] + rest[5],
    )
end

struct _CovCFPrecomputed{FT}
    cf_zero::FT
    inv_sqrt2π::FT
    c_trunc::FT
    c_finite::Bool
    cdf_neg_c::FT
    exp_neg_c2_half::FT
    Z_trunc::FT
    s_trunc::FT
end

function _CovCFPrecomputed(c_trunc::FT) where {FT}
    inv_sqrt2π = one(FT) / sqrt(FT(2) * FT(π))
    cf_zero = normal_cdf(_compute_z(zero(FT)))
    c_finite = isfinite(c_trunc)
    c_fin = ifelse(c_finite, c_trunc, one(FT))
    φc = exp(-c_fin^2 / 2) * inv_sqrt2π
    cdf_neg_c = c_finite ? normal_cdf(-c_fin, φc) : zero(FT)
    exp_neg_c2_half = c_finite ? exp(-c_fin^2 / 2) : zero(FT)
    Z_trunc = c_finite ? (one(FT) - 2 * cdf_neg_c) : one(FT)
    s_trunc = c_finite ? sqrt(Z_trunc / (Z_trunc - 2 * c_fin * φc)) : one(FT)
    return _CovCFPrecomputed{FT}(
        cf_zero,
        inv_sqrt2π,
        c_trunc,
        c_finite,
        cdf_neg_c,
        exp_neg_c2_half,
        Z_trunc,
        s_trunc,
    )
end

"""
    CovCacheCloudFractionEDMFColumnSweep(...) <: ColumnSweep

Column sweep of `_set_covariance_cache_and_cloud_fraction_fused_edmf!` for
`PrognosticEDMFX`: at each point, the guarded-Aitken Picard iteration of the
cloud fraction with the SGS covariances, mixing length, and variance fidelity
(`_picard_cov_aitken_step`), then the SGS moments and the final cloud fraction,
written to `p.precomputed` in one kernel launch.

The type parameter `Flags` is a `NamedTuple` of `Bool`s that selects the code
paths of the kernel at compile time (`_sweep_flags`): `uses_hgrad`,
`diag_corr`, `has_disp`, `is_0m`, `use_updraft_α`, `has_sgs_moments`,
`has_cf0`, `is_noneq`, and `is_quad`.
"""
struct CovCacheCloudFractionEDMFColumnSweep{
    Flags,
    THP,
    TMP,
    TCM,
    MPM,
    TCP,
    SFP,
    SBM,
    SFL,
    FT,
} <: ColumnSweep
    thermo_params::THP
    τ_mp_params::TMP
    turbconv_model::TCM
    microphysics_model::MPM
    turbconv_params::TCP
    sf_params::SFP
    scale_blending_method::SBM
    σ_floor::SFL
    cov::_SGSCovScalars{FT}
    c_u::FT
    c_u_strat::FT
    φ_ref::FT
    T_warm_start::FT
    T_warm_end::FT
    α_min::FT
    α_max::FT
    T_min_sgs::FT
    inv_blend::Bool
    use_noneq_gate::Bool
    use_horiz_updraft_gate::Bool
    use_horiz_stratiform_weight::Bool
    pre::_CovCFPrecomputed{FT}
end

# Points within a column are independent and use only scalar registers (no
# shared-memory buffers), so GPU column sweeps launch as a zero-shmem sub-block
# with one thread per level.
DataLayouts.required_shared_memory(::CovCacheCloudFractionEDMFColumnSweep, args...) = 0
DataLayouts.uses_shared_memory(::CovCacheCloudFractionEDMFColumnSweep, args...) = false

@inline _sweep_flags(::CovCacheCloudFractionEDMFColumnSweep{Flags}) where {Flags} =
    Flags

@inline function _cov_cache_scalar_step(
    sw::CovCacheCloudFractionEDMFColumnSweep,
    cf_in::FT,
    lvl,
    inv_diag,
) where {FT}
    (; uses_hgrad, diag_corr, has_disp, is_0m, use_updraft_α) = _sweep_flags(sw)
    z_FT = zero(FT)
    one_FT = one(FT)
    cov = sw.cov
    pre = sw.pre

    buoygrad = blended_N²(lvl.bg_c, cf_in, lvl.∂θ∂z, lvl.∂q∂z)
    l_mix = _edmf_cell_lmix(
        sw.turbconv_params,
        sw.sf_params,
        cov.vkc,
        lvl.ustar,
        lvl.z_k,
        lvl.z_sfc,
        lvl.Δ_f_k,
        lvl.sfc_tke,
        buoygrad,
        lvl.tke_k,
        lvl.L_mo,
        lvl.srn_k,
        sw.scale_blending_method,
    )

    l_mix_disp = buoyancy_bounded_mixing_length(l_mix, inv_diag.κ_b_eff, lvl.N²_disp)
    l_d = _sgs_displacement_length(
        l_mix_disp, inv_diag.κ_b_eff, lvl.N²_disp,
        cov.c_b_κ_min, cov.τ_0, inv_diag.z_agl, lvl.Δz_k, Val(true),
    )

    ℓ_v_q² = cov.two_c_σ * l_d^2
    ℓ_v_θ² = cov.r_v_θ_sq * ℓ_v_q²
    ℓ_v_θq = cov.r_v_θ * ℓ_v_q²

    q′q′_raw = displacement_covariance(cov.ℓ_h_q², ℓ_v_q², lvl.inv_q, lvl.∂q∂z, lvl.∂q∂z)
    T′T′ =
        inv_diag.∂T_∂θ² *
        displacement_covariance(cov.ℓ_h_θ², ℓ_v_θ², lvl.inv_θ, lvl.∂θ∂z, lvl.∂θ∂z)
    T′q′ = if diag_corr
        _sgs_capped_T′q′(
            lvl.∂T_∂θ, cov.ℓ_h_θq, ℓ_v_θq, lvl.inv_θq,
            lvl.∂θ∂z, lvl.∂q∂z, q′q′_raw, inv_diag.q_rel_cap²,
        )
    else
        z_FT
    end
    disp_S = if has_disp
        displacement_curvature_coefficients(
            cov.sqrt_two_c_σ * l_d,
            inv_diag.χ_k,
            lvl.∂q∂z,
            lvl.∂θ∂z,
            lvl.d²q_dz²,
            lvl.d²θ_dz²,
        )
    else
        (; lin = z_FT, curv = z_FT)
    end
    q′q′ = min(q′q′_raw, inv_diag.q_rel_cap²)
    corr_Tq = if diag_corr
        sgs_correlation_Tq(T′T′, q′q′, T′q′, lvl.T_mean, lvl.q_mean, cov.corr_fallback)
    else
        cov.corr_fallback
    end

    σ_S = _sgs_linear_sigma_S_given_γ(lvl.γ_k, T′T′, q′q′, corr_Tq)

    α_eq, q_c_eq = if is_0m
        (one_FT / cov.A, z_FT)
    else
        q_c_eq_loc = _equilibrium_condensate_pre(
            lvl.mu_S_raw, σ_S, disp_S.lin, disp_S.curv, pre,
        )
        α_loc = _sgs_variance_fidelity_given_eq(
            cov.A, lvl.τ_mp_k, inv_diag.c_d_sqrt_tke, l_mix_disp,
            cov.w_eq, lvl.q_c, q_c_eq_loc, cov.q_min,
        )
        (α_loc, q_c_eq_loc)
    end
    f_neq_raw =
        sw.use_noneq_gate ?
        env_detrained_condensate_fraction(lvl.q_c, q_c_eq) : one_FT
    α_eq_eff, f_neq_1 = if uses_hgrad && (cov.c_h > z_FT || cov.c_neq > z_FT)
        f_h = _sgs_horiz_variance_share(
            cov.ℓ_h_q², cov.ℓ_h_θ², cov.ℓ_h_θq,
            lvl.inv_q, lvl.inv_θ, lvl.inv_θq,
            lvl.γ_k, lvl.∂T_∂θ, q′q′_raw, inv_diag.q_rel_cap²,
            σ_S, diag_corr, cov.corr_fallback,
        )
        G_bl, G_inv = _sgs_horiz_bl_inv_gates(
            lvl.Π_lts, cov.Π_lts0, cov.ΔΠ_lts0, lvl.Π_5,
        )
        α_eff = if cov.c_h > z_FT
            α_eq * _sgs_horiz_fidelity_factor_given_gates(
                cov.c_h, f_h, lvl.λ_env, lvl.w_st_share, G_bl, G_inv,
                sw.use_horiz_updraft_gate, lvl.W_up_raw,
                sw.use_horiz_stratiform_weight,
            )
        else
            α_eq
        end
        f_neq_h = _sgs_horiz_noneq_relax(f_neq_raw, cov.c_neq, f_h, G_bl, G_inv)
        (α_eff, f_neq_h)
    else
        (α_eq, f_neq_raw)
    end
    f_neq = if cov.c_neq_reg > z_FT
        G_bl_reg, G_inv_reg = _sgs_horiz_bl_inv_gates(
            lvl.Π_lts, cov.Π_lts0_reg, cov.ΔΠ_lts0_reg, lvl.Π_5,
        )
        _sgs_inv_noneq_relax(f_neq_1, cov.c_neq_reg, G_bl_reg, G_inv_reg)
    else
        f_neq_1
    end
    α_val = if use_updraft_α
        _sgs_blend_updraft_fidelity(
            α_eq_eff,
            lvl.q_c_up,
            σ_S,
            lvl.W_up * f_neq,
            lvl.c_u_eff,
            sw.α_min,
            sw.α_max,
        )
    else
        α_eq_eff
    end
    return (; buoygrad, l_mix, q′q′, T′T′, corr_Tq, disp_S, σ_S, α = α_val, q_c_eq)
end

@inline function _picard_cov_aitken_step(
    sw::CovCacheCloudFractionEDMFColumnSweep,
    c0::FT,
    q_c::FT,
    mu_S_k::FT,
    a_env_k::FT,
    up_cf_sum::FT,
    lvl,
) where {FT}
    (; has_disp, is_0m, is_quad) = _sweep_flags(sw)
    z_FT = zero(FT)
    cov = sw.cov
    pre = sw.pre
    inv_diag = (;
        z_agl = lvl.z_k - lvl.z_sfc,
        κ_b_eff = cov.κ_b_per_tke * lvl.tke_pos,
        q_rel_cap² = (cov.r_max * lvl.q_mean)^2,
        ∂T_∂θ² = lvl.∂T_∂θ^2,
        χ_k = cov.r_v_θ * lvl.γ_k * lvl.∂T_∂θ,
        c_d_sqrt_tke = cov.c_d * sqrt(lvl.tke_pos),
    )
    # Iterate 1 is the Picard step from `c0`, iterate 2 the Aitken step, and
    # iterate 3 the evaluation at the accelerated value. Without condensate,
    # the cloud fraction is known and only iterate 3 runs. An iterate that
    # reproduces its input exits with the state evaluated at it.
    no_condensate = q_c <= z_FT
    cf_in = ifelse(no_condensate, a_env_k * pre.cf_zero + up_cf_sum, c0)
    iter = ifelse(no_condensate, 3, 1)
    while true
        st = _cov_cache_scalar_step(sw, cf_in, lvl, inv_diag)
        iter == 3 && return (st, cf_in)
        σ_it = is_quad ? st.σ_S : ϵ_numerics(FT)
        q_c_eq_it = if !has_disp && !is_0m && is_quad && (mu_S_k == lvl.mu_S_raw)
            st.q_c_eq
        else
            _truncated_displacement_condensate_pre(mu_S_k, σ_it, pre)
        end
        c_env = _compute_cloud_fraction_given_eq(
            q_c, mu_S_k, σ_it, st.α, sw.σ_floor, q_c_eq_it, pre.cf_zero,
        )
        c_new = a_env_k * c_env + up_cf_sum
        # At iterate 2, `cf_in` is the Picard iterate `c1`.
        c_next = ifelse(iter == 1, c_new, _aitken_picard_helper(c0, cf_in, c_new))
        c_next === cf_in && return (st, cf_in)
        cf_in = c_next
        iter += 1
    end
end

struct _CovCacheCFEDMFPointOp{SW, OFV, YFV, EFV, GFV, MFV, COL}
    sw::SW
    out_fv::OFV
    yc_fv::YFV
    env_fv::EFV
    grad_fv::GFV
    geom_fv::MFV
    col::COL
end

@inline (op::_CovCacheCFEDMFPointOp)(idx, _) =
    _cov_cache_cf_edmf_point!(
        op.sw,
        op.out_fv,
        op.yc_fv,
        op.env_fv,
        op.grad_fv,
        op.geom_fv,
        op.col,
        Int(idx[1]),
    )

function (sw::CovCacheCloudFractionEDMFColumnSweep)(o, Yc, env, grad, geom)
    (; uses_hgrad, is_noneq) = _sweep_flags(sw)
    FT = typeof(sw.c_u)
    out_fv = (;
        ᶜbuoy_fv = Fields.field_values(o.ᶜbuoygrad),
        ᶜlmix_fv = Fields.field_values(o.ᶜl_mix),
        ᶜqq_fv = Fields.field_values(o.ᶜq′q′),
        ᶜTT_fv = Fields.field_values(o.ᶜT′T′),
        ᶜcorr_fv = Fields.field_values(o.ᶜcorr_Tq),
        ᶜα_fv = Fields.field_values(o.ᶜα),
        ᶜdisp_fv = Fields.field_values(o.ᶜdisp_S),
        ᶜcf_fv = Fields.field_values(o.ᶜcloud_fraction),
        ᶜcf0_fv = Fields.field_values(o.ᶜcloud_fraction⁰),
        ᶜmom_fv = Fields.field_values(o.ᶜsgs_moments),
        ᶜq_precip_fv = Fields.field_values(o.ᶜq_precip),
    )

    Yc_ρ_fv = Fields.field_values(Yc.ρ)
    Yc_ρtke_fv = Fields.field_values(Yc.ρtke)
    yc_fv = (;
        Yc_ρ_fv,
        Yc_sgs_fv = Fields.field_values(Yc.sgsʲs),
        Yc_ρtke_fv,
        Yc_ρql_fv = is_noneq ? Fields.field_values(Yc.ρq_lcl) : Yc_ρ_fv,
        Yc_ρqi_fv = is_noneq ? Fields.field_values(Yc.ρq_icl) : Yc_ρ_fv,
        Yc_ρqr_fv = is_noneq ? Fields.field_values(Yc.ρq_rai) : Yc_ρ_fv,
        Yc_ρqs_fv = is_noneq ? Fields.field_values(Yc.ρq_sno) : Yc_ρ_fv,
    )

    env_fv = (;
        ᶜT0_fv = Fields.field_values(env.ᶜT⁰),
        ᶜp_fv = Fields.field_values(env.ᶜp),
        ᶜqt0_fv = Fields.field_values(env.ᶜq_tot_nonneg⁰),
        ᶜql0_fv = Fields.field_values(env.ᶜq_liq⁰),
        ᶜqi0_fv = Fields.field_values(env.ᶜq_ice⁰),
        ᶜΦ_fv = Fields.field_values(env.ᶜΦ),
    )

    grad_fv = (;
        ᶜbg_fv = Fields.field_values(grad.ᶜbg_coeffs),
        ᶠdθ_fv = Fields.field_values(grad.ᶠ∂θli∂z),
        ᶠdq_fv = Fields.field_values(grad.ᶠ∂qt∂z),
        ᶜinv_q_fv = Fields.field_values(grad.ᶜinv_q),
        ᶜinv_θ_fv = Fields.field_values(grad.ᶜinv_θ),
        ᶜinv_θq_fv = Fields.field_values(grad.ᶜinv_θq),
        ᶜsrn_fv = Fields.field_values(grad.ᶜstrain_rate_norm),
    )

    geom_fv = (;
        ᶜlg_fv = Fields.field_values(geom.ᶜlg),
        ᶜΔz_fv = Fields.field_values(geom.ᶜΔz),
    )
    col = @inbounds (;
        nc = Spaces.nlevels(axes(o.ᶜbuoygrad)),
        z_sfc = Fields.field_values(geom.z_sfc)[],
        ustar = Fields.field_values(geom.sfc_conditions.ustar)[],
        L_mo = Fields.field_values(geom.sfc_conditions.obukhov_length)[],
        sfc_tke = specific(Yc_ρtke_fv[1], Yc_ρ_fv[1]),
        Π_lts = (
            (
                uses_hgrad &&
                (sw.cov.c_h > zero(FT) || sw.cov.c_neq > zero(FT)) &&
                sw.cov.ΔΠ_lts0 > zero(FT)
            ) || (
                sw.cov.c_neq_reg > zero(FT) && sw.cov.ΔΠ_lts0_reg > zero(FT)
            )
        ) ? Fields.field_values(geom.ᶜΠ_lts)[] : zero(FT),
    )

    op = _CovCacheCFEDMFPointOp(sw, out_fv, yc_fv, env_fv, grad_fv, geom_fv, col)
    DataLayouts.foreach_point(op, out_fv.ᶜbuoy_fv; enumerate = Val(true))
end

@inline function _cov_cache_cf_edmf_point!(
    sw::CovCacheCloudFractionEDMFColumnSweep,
    out_fv,
    yc_fv,
    env_fv,
    grad_fv,
    geom_fv,
    col,
    k::Int,
)
    (;
        uses_hgrad, diag_corr, has_disp, is_0m, use_updraft_α,
        has_sgs_moments, has_cf0, is_noneq, is_quad,
    ) = _sweep_flags(sw)
    (; thermo_params, τ_mp_params) = sw
    FT = typeof(sw.c_u)
    z_FT = zero(FT)
    eps_FT = eps(FT)
    ϵ_num_FT = ϵ_numerics(FT)
    fmin_FT = floatmin(FT)
    nc = col.nc
    pre = sw.pre

    @inbounds begin
        ρ_gm = yc_fv.Yc_ρ_fv[k]
        sgsʲs_k = yc_fv.Yc_sgs_fv[k]
        ρa⁰_k = ρa⁰(ρ_gm, sgsʲs_k, sw.turbconv_model)

        T_mean = env_fv.ᶜT0_fv[k]
        p_k = env_fv.ᶜp_fv[k]
        q_mean = env_fv.ᶜqt0_fv[k]
        q_liq0_k = env_fv.ᶜql0_fv[k]
        q_ice0_k = env_fv.ᶜqi0_fv[k]
        ρ_env = max(
            eps_FT,
            TD.air_density(thermo_params, T_mean, p_k, q_mean, q_liq0_k, q_ice0_k),
        )

        q_lcl, q_icl, q_precip = if is_noneq
            weight⁰ =
                sgs_weight_function(ρa⁰_k / ρ_gm, sw.turbconv_model.a_half)
            ql_e = max(
                z_FT,
                specific_env_value(
                    @name(q_lcl), yc_fv.Yc_ρql_fv[k], ρ_gm, sgsʲs_k, ρa⁰_k,
                    weight⁰,
                ),
            )
            qi_e = max(
                z_FT,
                specific_env_value(
                    @name(q_icl), yc_fv.Yc_ρqi_fv[k], ρ_gm, sgsʲs_k, ρa⁰_k,
                    weight⁰,
                ),
            )
            qr_e = max(
                z_FT,
                specific_env_value(
                    @name(q_rai), yc_fv.Yc_ρqr_fv[k], ρ_gm, sgsʲs_k, ρa⁰_k,
                    weight⁰,
                ),
            )
            qs_e = max(
                z_FT,
                specific_env_value(
                    @name(q_sno), yc_fv.Yc_ρqs_fv[k], ρ_gm, sgsʲs_k, ρa⁰_k,
                    weight⁰,
                ),
            )
            (ql_e, qi_e, qr_e + qs_e)
        else
            (q_liq0_k, q_ice0_k, z_FT)
        end
        q_cloud_raw = q_mean - q_precip
        q_cloud = max(z_FT, q_cloud_raw)
        q_c = q_lcl + q_icl

        bg_c = grad_fv.ᶜbg_fv[k]
        lg_k = geom_fv.ᶜlg_fv[k]
        z_k = lg_k.coordinates.z
        Δz_k = geom_fv.ᶜΔz_fv[k]
        Δ_f_k = resolvability_filter_scale(sw.cov.Δx_h_filter, Δz_k)
        # Match `BottomBiasedF2C(bottom = SetValue(1 + half))` and
        # `TopBiasedF2C(top = SetValue(nc - half))` of `ᶜVanLeer_gradient`.
        k_lo = nc >= 2 ? (k == 1 ? 2 : k) : 2
        k_hi = nc >= 2 ? (k == nc ? nc : k + 1) : 1
        f_θ_lo = grad_fv.ᶠdθ_fv[k_lo]
        f_θ_hi = grad_fv.ᶠdθ_fv[k_hi]
        f_q_lo = grad_fv.ᶠdq_fv[k_lo]
        f_q_hi = grad_fv.ᶠdq_fv[k_hi]
        ∂θ∂z = harmonic_mean(f_θ_lo, f_θ_hi)
        ∂q∂z = harmonic_mean(f_q_lo, f_q_hi)
        N²_disp = max(
            dry_N²(bg_c, f_θ_lo, f_q_lo),
            dry_N²(bg_c, f_θ_hi, f_q_hi),
        )
        d²q_dz² = has_disp ? (f_q_hi - f_q_lo) / Δz_k : z_FT
        d²θ_dz² = has_disp ? (f_θ_hi - f_θ_lo) / Δz_k : z_FT

        θ_li_mean = TD.liquid_ice_pottemp(
            thermo_params, T_mean, ρ_env, q_mean, q_lcl, q_icl,
        )
        ∂T_∂θ = ∂T_∂θ_li(
            thermo_params, T_mean, θ_li_mean, q_lcl, q_icl, q_mean, ρ_env,
        )
        γ_k = FT(TD.∂q_vap_sat_∂T(thermo_params, T_mean, ρ_env))
        q_sat_k = TD.q_vap_saturation(thermo_params, T_mean, ρ_env)
        mu_S_k = q_cloud - q_sat_k
        mu_S_raw = q_cloud_raw - q_sat_k
        τ_mp_k = if !is_0m
            sgs_microphysics_relaxation_time(
                τ_mp_params, thermo_params, T_mean, ρ_env, q_cloud_raw, q_lcl, q_icl,
            )
        else
            z_FT
        end

        tke_k = specific(yc_fv.Yc_ρtke_fv[k], ρ_gm)
        tke_pos = max(tke_k, z_FT)
        srn_k = grad_fv.ᶜsrn_fv[k]
        if uses_hgrad
            inv_q = grad_fv.ᶜinv_q_fv[k]
            inv_θq = grad_fv.ᶜinv_θq_fv[k]
            inv_θ = grad_fv.ᶜinv_θ_fv[k]
        else
            inv_q = z_FT
            inv_θq = z_FT
            inv_θ = z_FT
        end

        a_env_k = draft_area(ρa⁰_k, ρ_env)
        Φ_k = env_fv.ᶜΦ_fv[k]
        up_cf_sum, af, aq, afL, a_sum = _updraft_cf_and_fidelity_terms(
            sgsʲs_k,
            Φ_k,
            p_k,
            sw.T_min_sgs,
            thermo_params,
            sw.microphysics_model,
            sw.turbconv_params,
            sw.σ_floor.σ_abs,
            Val(use_updraft_α),
        )
        q_c_up = use_updraft_α ? aq / max(af, fmin_FT) : z_FT
        c_u_eff =
            use_updraft_α ?
            _updraft_fidelity_coeff(
                sw.c_u, sw.c_u_strat, sw.φ_ref, aq, a_sum, q_c, T_mean,
                sw.T_warm_start, sw.T_warm_end, sw.inv_blend,
            ) : sw.c_u
        use_horiz_gates = uses_hgrad && (sw.cov.c_h > z_FT || sw.cov.c_neq > z_FT)
        use_inv_noneq = sw.cov.c_neq_reg > z_FT
        λ_env = if use_updraft_α || use_horiz_gates
            TD.liquid_fraction(thermo_params, T_mean, q_lcl, q_icl)
        else
            z_FT
        end
        w_st_share = if use_updraft_α && use_horiz_gates
            _updraft_stratiform_share_weight(sw.φ_ref, aq, a_sum, q_c)
        else
            one(FT)
        end
        Π_5 = if use_horiz_gates || use_inv_noneq
            ref_H = max(p_k / (ρ_env * sw.cov.grav), fmin_FT)
            max(z_k - col.z_sfc, z_FT) / ref_H
        else
            z_FT
        end
        # The blend weight of `updraft_variance_fidelity` times the liquid
        # fraction `λ_env` of the environment condensate;
        # `_cov_cache_scalar_step` multiplies in its non-equilibrium fraction
        # `f_neq` when `sw.use_noneq_gate` is true.
        W_up_raw = use_updraft_α ? afL / max(a_sum, fmin_FT) : z_FT
        W_up = W_up_raw * λ_env

        lvl = (;
            bg_c, ∂θ∂z, ∂q∂z, N²_disp, d²q_dz², d²θ_dz²,
            z_k, z_sfc = col.z_sfc, Δz_k, Δ_f_k,
            ustar = col.ustar, L_mo = col.L_mo, sfc_tke = col.sfc_tke,
            tke_k, tke_pos, srn_k,
            inv_q, inv_θq, inv_θ, T_mean, q_mean, ∂T_∂θ, γ_k,
            q_c, mu_S_raw, τ_mp_k, q_c_up, W_up, W_up_raw, c_u_eff,
            λ_env, w_st_share, Π_5, Π_lts = col.Π_lts,
        )

        st3, c_ait = _picard_cov_aitken_step(
            sw, out_fv.ᶜcf_fv[k], q_c, mu_S_k, a_env_k, up_cf_sum, lvl,
        )

        out_fv.ᶜbuoy_fv[k] = st3.buoygrad
        out_fv.ᶜlmix_fv[k] = st3.l_mix
        out_fv.ᶜqq_fv[k] = st3.q′q′
        out_fv.ᶜTT_fv[k] = st3.T′T′
        out_fv.ᶜcorr_fv[k] = st3.corr_Tq
        out_fv.ᶜα_fv[k] = st3.α
        if has_disp
            out_fv.ᶜdisp_fv[k] = st3.disp_S
        end

        if has_sgs_moments
            lin_mom = has_disp ? st3.disp_S.lin : z_FT
            curv_mom = has_disp ? st3.disp_S.curv : z_FT
            sgs_mom, σ_fin, q_c_eq_fin = if is_quad
                σ3 = st3.σ_S
                can_reuse = !is_0m && (mu_S_k == lvl.mu_S_raw)
                q_c_eq =
                    can_reuse ? st3.q_c_eq :
                    _equilibrium_condensate_pre(mu_S_k, σ3, lin_mom, curv_mom, pre)
                (
                    _sgs_moments_given_eq(
                        q_c, mu_S_k, σ3, st3.α, q_c_eq, curv_mom, sw.cov.c_trunc,
                    ),
                    σ3,
                    q_c_eq,
                )
            else
                (
                    _gridmean_sgs_moments(q_c, q_cloud, q_sat_k),
                    ϵ_num_FT,
                    _equilibrium_condensate_pre(mu_S_k, ϵ_num_FT, lin_mom, curv_mom, pre),
                )
            end
            out_fv.ᶜmom_fv[k] = sgs_mom
            cf_env_fin = _compute_cloud_fraction_given_eq(
                q_c, mu_S_k, σ_fin, st3.α, sw.σ_floor, q_c_eq_fin, pre.cf_zero,
            )
            if has_cf0
                out_fv.ᶜcf0_fv[k] = cf_env_fin
            end
            out_fv.ᶜcf_fv[k] = a_env_k * cf_env_fin + up_cf_sum
            out_fv.ᶜq_precip_fv[k] = q_precip
        else
            out_fv.ᶜcf_fv[k] = c_ait
        end
    end
end

@noinline function _launch_cov_cache_cf_edmf!(
    τ_mp_params,
    ::Val{Flags},
    thermo_params,
    turbconv_model,
    microphysics_model,
    turbconv_params,
    sf_params,
    scale_blending_method,
    σ_floor,
    cov::_SGSCovScalars{FT},
    c_u::FT,
    c_u_strat::FT,
    φ_ref::FT,
    T_warm_start::FT,
    T_warm_end::FT,
    α_min::FT,
    α_max::FT,
    T_min_sgs::FT,
    inv_blend::Bool,
    use_noneq_gate::Bool,
    use_horiz_updraft_gate::Bool,
    use_horiz_stratiform_weight::Bool,
    pre::_CovCFPrecomputed{FT},
    out,
    Yc,
    env_in,
    grad_in,
    geom_in,
) where {Flags, FT}
    sw = CovCacheCloudFractionEDMFColumnSweep{
        Flags,
        typeof(thermo_params),
        typeof(τ_mp_params),
        typeof(turbconv_model),
        typeof(microphysics_model),
        typeof(turbconv_params),
        typeof(sf_params),
        typeof(scale_blending_method),
        typeof(σ_floor),
        FT,
    }(
        thermo_params,
        τ_mp_params,
        turbconv_model,
        microphysics_model,
        turbconv_params,
        sf_params,
        scale_blending_method,
        σ_floor,
        cov,
        c_u,
        c_u_strat,
        φ_ref,
        T_warm_start,
        T_warm_end,
        α_min,
        α_max,
        T_min_sgs,
        inv_blend,
        use_noneq_gate,
        use_horiz_updraft_gate,
        use_horiz_stratiform_weight,
        pre,
    )
    # Cap registers at 48/thread (512–1024 threads/SM on Ampere/Hopper) so
    # the fused SGS covariance + cloud-fraction kernel keeps high occupancy.
    DataLayouts.foreach_column(
        sw,
        out,
        Yc,
        env_in,
        grad_in,
        geom_in;
        maxregs = Val(48),
    )
    return nothing
end

function _set_covariance_cache_and_cloud_fraction_fused_edmf!(
    Y, p, thermo_params, ::Val{uses_hgrad},
) where {uses_hgrad}
    FT = eltype(p.params)
    diag_corr = p.atmos.tq_correlation_model isa DiagnosedTqCorrelation
    has_disp = hasproperty(p.precomputed, :ᶜdisp_S)
    is_0m = p.atmos.microphysics_model isa EquilibriumMicrophysics0M
    # `ᶜprecip_frac` is allocated with `ᶜsgs_moments`.
    has_sgs_moments = hasproperty(p.precomputed, :ᶜsgs_moments)
    has_cf0 = has_sgs_moments && hasproperty(p.precomputed, :ᶜcloud_fraction⁰)
    is_noneq = p.atmos.microphysics_model isa NonEquilibriumMicrophysics
    use_updraft_α =
        p.atmos.sgs_variance_fidelity_model isa UpdraftVarianceFidelity &&
        is_noneq

    turbconv_model = p.atmos.turbconv_model
    microphysics_model = p.atmos.microphysics_model
    sgs_quad = p.atmos.sgs_quadrature
    is_quad = !not_quadrature(sgs_quad)
    scale_blending_method = p.atmos.edmfx_model.scale_blending_method
    cp = _sgs_covariance_params(Y, p, thermo_params)
    σ_floor = cloud_fraction_floor(p.params)
    c_u = FT(CAP.sgs_fidelity_updraft_coeff(p.params))
    c_u_strat_raw = FT(CAP.sgs_fidelity_updraft_coeff_stratiform(p.params))
    c_u_strat = c_u_strat_raw >= zero(FT) ? c_u_strat_raw : c_u
    φ_ref = FT(CAP.sgs_fidelity_updraft_share_ref(p.params))
    T_warm_start = FT(CAP.sgs_fidelity_updraft_warm_ramp_start(p.params))
    T_warm_end = FT(CAP.sgs_fidelity_updraft_warm_ramp_end(p.params))
    inv_blend = CAP.sgs_fidelity_updraft_inv_blend(p.params) > zero(FT)
    α_min = FT(CAP.sgs_fidelity_updraft_min(p.params))
    α_max = inv(one(FT) - cp.cov.w_eq)
    pre = _CovCFPrecomputed(cp.cov.c_trunc)

    (;
        ᶜbuoygrad, ᶜl_mix, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜα, ᶜcloud_fraction,
        ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z,
        ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        sfc_conditions, ᶜstrain_rate_norm,
    ) = p.precomputed

    ᶜdisp_S = has_disp ? p.precomputed.ᶜdisp_S : ᶜcorr_Tq
    ᶜcloud_fraction⁰ = has_cf0 ? p.precomputed.ᶜcloud_fraction⁰ : ᶜcloud_fraction
    ᶜsgs_moments = has_sgs_moments ? p.precomputed.ᶜsgs_moments : ᶜcorr_Tq
    ᶜq_precip = has_sgs_moments ? p.scratch.ᶜtemp_scalar_7 : ᶜcloud_fraction

    out = (;
        ᶜbuoygrad, ᶜl_mix, ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜα, ᶜdisp_S,
        ᶜcloud_fraction, ᶜcloud_fraction⁰, ᶜsgs_moments, ᶜq_precip,
    )
    env_in = (;
        ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        p.core.ᶜΦ,
    )
    (; ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq) = p.precomputed
    grad_in = (;
        ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z,
        ᶜinv_q = ᶜhgrad_inv_q, ᶜinv_θ = ᶜhgrad_inv_θ, ᶜinv_θq = ᶜhgrad_inv_θq,
        ᶜstrain_rate_norm,
    )
    has_hgrad_lts =
        uses_hgrad &&
        (cp.cov.c_h > zero(FT) || cp.cov.c_neq > zero(FT)) &&
        cp.cov.ΔΠ_lts0 > zero(FT)
    has_inv_noneq =
        cp.cov.c_neq_reg > zero(FT) && cp.cov.ΔΠ_lts0_reg > zero(FT)
    has_lts = has_hgrad_lts || has_inv_noneq
    if has_lts
        _compute_column_lts!(
            p.scratch.temp_field_level_4,
            Y,
            p,
            thermo_params,
            Val(true),
            Val(is_noneq),
        )
    end
    ᶜΠ_lts = has_lts ? p.scratch.temp_field_level_4 : Fields.level(Y.c.ρ, 1)
    geom_in = (;
        ᶜlg = Fields.local_geometry_field(Y.c),
        ᶜΔz = Fields.Δz_field(axes(Y.c)),
        z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half),
        sfc_conditions,
        ᶜΠ_lts,
    )
    flags = Val((;
        uses_hgrad,
        diag_corr,
        has_disp,
        is_0m,
        use_updraft_α,
        has_sgs_moments,
        has_cf0,
        is_noneq,
        is_quad,
    ))
    launch_args = (
        flags,
        thermo_params,
        turbconv_model,
        microphysics_model,
        cp.turbconv_params,
        cp.sf_params,
        scale_blending_method,
        σ_floor,
        cp.cov,
        c_u,
        c_u_strat,
        φ_ref,
        T_warm_start,
        T_warm_end,
        α_min,
        α_max,
        FT(CAP.T_min_sgs(p.params)),
        inv_blend,
        cp.use_noneq_gate,
        cp.use_horiz_updraft_gate,
        cp.use_horiz_stratiform_weight,
        pre,
        out,
        Y.c,
        env_in,
        grad_in,
        geom_in,
    )
    if cp.uses_1m_times
        τ_mp_params = CAP.microphysics_1m_params(p.params)
        _launch_cov_cache_cf_edmf!(τ_mp_params, launch_args...)
    else
        τ_mp_params = ConstantMicrophysicsTimescales(
            FT(CAP.condensation_evaporation_timescale(p.params)),
            FT(CAP.sublimation_deposition_timescale(p.params)),
        )
        _launch_cov_cache_cf_edmf!(τ_mp_params, launch_args...)
    end
    if has_sgs_moments
        f_decay =
            clamp(FT(CAP.sgs_precip_overlap_decay(p.params)), zero(FT), one(FT))
        _precip_fraction_sweep!(
            p.precomputed.ᶜprecip_frac, ᶜcloud_fraction, ᶜq_precip, f_decay,
            cp.cov.q_min,
        )
    end
    return nothing
end

# ============================================================================
# SGS Moments — linearized saturation-excess moments
# ============================================================================
#
# The saturation variable is the linear excess S = q_tot − q_sat, linearized
# about the subdomain mean (T_mean, ρ) with the Clausius–Clapeyron slope
# γ = ∂q_sat/∂T:
#
#     μ_S = q_tot_mean − q_sat(T_mean, ρ),
#     σ_S = sqrt(σ_q² − 2 γ ρ_{Tq} σ_T σ_q + γ² σ_T²).
#
# They drive the truncated-Gaussian cloud fraction, the Lagrange multipliers of
# the 1M condensate closures and the conditional-moment node rule.

"""
    _sgs_saturation_moments(thp, ρ, T_mean, q_tot_mean,
                            sgs_quad, T′T′, q′q′, corr_Tq)

μ_S and σ_S of the linear saturation excess S = q_tot − q_sat, from the
subdomain mean state and the SGS (co)variances (`_sgs_linear_sigma_S`).
Without SGS sampling (`nothing`, `GridMeanSGS`) all mass sits at the mean and
`σ_S = ϵ_numerics(FT)`; σ_S is floored there so the normalised closure
`C = q_c / (α·σ_S)` stays well-conditioned.

Returns `(; mu_S, sigma_S)`.
"""
@inline function _sgs_saturation_moments(
    thp, ρ, T_mean, q_tot_mean,
    sgs_quad, T′T′, q′q′, corr_Tq,
)
    FT = typeof(ρ)
    mu_S = q_tot_mean - TD.q_vap_saturation(thp, T_mean, ρ)
    sigma_S =
        not_quadrature(sgs_quad) ? ϵ_numerics(FT) :
        _sgs_linear_sigma_S(thp, ρ, T_mean, T′T′, q′q′, corr_Tq)
    return (; mu_S, sigma_S)
end

# `σ_S` of `_sgs_linear_sigma_S` for a given `γ = ∂q_sat/∂T`.
@inline function _sgs_linear_sigma_S_given_γ(γ, T′T′, q′q′, corr_Tq)
    FT = typeof(γ)
    (σ_q, σ_T, corr) = sgs_stddevs_and_correlation(q′q′, T′T′, corr_Tq)
    var_S = (σ_q - γ * σ_T)^2 + 2 * γ * σ_T * σ_q * (one(FT) - corr)
    return max(sqrt(var_S), ϵ_numerics(FT))
end

"""
    _sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr_Tq)

Linearized Clausius–Clapeyron saturation-excess standard deviation
`σ_S = sqrt(σ_q² − 2 γ corr_Tq σ_T σ_q + γ² σ_T²)` with
`γ = ∂q_sat/∂T(T, ρ)`, floored at `ϵ_numerics(FT)`. The variance is evaluated
as `(σ_q − γ σ_T)² + 2 γ σ_T σ_q (1 − corr_Tq)`, a sum of two nonnegative
terms, which keeps its relative precision where the terms of the expanded form
cancel: where the fluctuations follow the saturation curve, `q′ ≈ γ T′`
(`σ_q ≈ γ σ_T`, `corr_Tq ≈ 1`).
"""
@inline function _sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr_Tq)
    FT = typeof(ρ)
    γ = FT(TD.∂q_vap_sat_∂T(thp, T, ρ))
    return _sgs_linear_sigma_S_given_γ(γ, T′T′, q′q′, corr_Tq)
end

# ============================================================================
# Cloud Fraction: truncated-Gaussian closure with Lagrange-multiplier inversion
# ============================================================================
#
# **Physical model**: the subgrid saturation excess S = q_tot − q_sat is
# assumed Gaussian: S ~ N(μ_S, σ_S²), with μ_S set analytically to the
# linearized mean μ_S = q_tot_mean − q_sat(T_mean, ρ) (exact under the
# same linearization that justifies Gaussianity of S) and σ_S the linearized
# width, σ_S² = σ_q² − 2 γ corr_Tq σ_T σ_q + γ² σ_T² with γ = ∂q_sat/∂T
# (`_sgs_linear_sigma_S`).
# Working with the centred excess S′ = S − μ_S ~ N(0, σ_S²), we seek a
# Lagrange multiplier λ that enforces mass conservation:
#
#     E[max(0, λ + α·S′)] = q_c,                                     (*)
#
# where α = `sgs_variance_fidelity` controls how much of the SGS variance is
# propagated into the local condensate (α = α_Da·α_eq ∈ (0, 1]; the
# equilibrium multiplier λ_eq has α = 1 and is the mean cloud excess). The effective
# scale `σ_S_eff = α · σ_S` uses the standard deviation returned by
# `_sgs_saturation_moments` (already floored at `ϵ_numerics(FT)` to keep
# the normalised problem well-conditioned for tiny variances).
#
# Introducing  z = λ / σ_S_eff  and  C = q_c / σ_S_eff,
# the truncated-Gaussian expectation in (*) evaluates to:
#
#     C = z·Φ(z) + φ(z),
#
# where Φ is the standard normal CDF and φ is its PDF.
#
# `λ_lagrange` is the solution of this continuous constraint
# (`_continuous_lagrange`): the conditional-moment node rule of the 1M
# microphysics integrates the kinked integrand max(0, ·) to CDF-approximation
# accuracy, so the continuous multiplier preserves the condensate at its nodes.
#
# The *cloud fraction* uses the augmented width (`_sgs_augmented_sigma`)
#
#     σ_aug = sqrt((α · σ_S)² + (ε_rel · δ_sub)² + σ_abs²),
#
# with the subsaturation deficit `δ_sub = max(0, −μ_S)`. The absolute floor
# `σ_abs` keeps CF finite in the singular limit `(q_c, σ_S²) → 0`. The
# deficit floor `ε_rel · δ_sub` (`cloud_fraction_eps_rel`, default 0.05) bounds
# the normalized condensate by `q_c / (ε_rel · δ_sub)`, so the cover of
# subsaturated air vanishes with its condensate where `α · σ_S` shrinks with
# `q_c`. Equilibrium condensate `min(q_c, q_c_eq)` is normalized by `σ_aug`
# and the non-equilibrium excess `max(0, q_c − q_c_eq)` by
# `sqrt(σ_aug² + δ_sub²)` (`_compute_cloud_fraction`). Saturated cloud decks
# (`μ_S ≥ 0`, where `δ_sub = 0`) reach overcast.
#
# Inverting C = z·Φ(z)+φ(z) for z uses Newton iteration on
# F(z) = z·Φ(z)+φ(z)−C with F′(z) = Φ(z):
#
#     z_{n+1} = (C − φ(z_n)) / Φ(z_n).
#
# **Algorithm** (two Newton steps with a fitted initial guess):
# 1. Initial guess:  Φ(z₀) = tanh(1.35·C)  [least-squares fit to exact solution],
#                    z₀    = Φ⁻¹(Φ(z₀))  via `normal_cdf_inv` (A&S 26.2.22).
#    The A&S inverse correctly scales as −√(−2 ln Φ(z₀)) in the tail, avoiding
#    the extreme underestimate of the tanh-based inverse that causes divergence.
# 2. Two Newton steps:  z₁ = (C − φ(z₀)) / Φ(z₀), then likewise z₂ from z₁
#    (skipped where Φ(z₁) ≤ ϵ_numerics; see `_compute_z`).
# 3. CF = Φ(z₂) via `normal_cdf` (A&S 26.2.17, max error ≈ 7.5×10⁻⁸).

"""
    sgs_microphysics_timescale(thp, T, τ_cond, τ_sub)

Phase-blended microphysics relaxation timescale
`τ_mp = λ_eq(T)·τ_cond + (1 − λ_eq(T))·τ_sub`, with `λ_eq` the equilibrium
liquid-fraction ramp. A phase of weight zero drops out even where its time is
infinite (a disabled process), so the blend stays finite at either end of the
ramp. Used by `sgs_variance_fidelity`.
"""
@inline function sgs_microphysics_timescale(thp, T, τ_cond, τ_sub)
    FT = typeof(T)
    λ_eq = FT(TD.liquid_fraction_ramp(thp, T))
    τ_l, τ_i = FT(τ_cond), FT(τ_sub)
    return ifelse(
        λ_eq >= one(FT),
        τ_l,
        ifelse(λ_eq <= zero(FT), τ_i, λ_eq * τ_l + (one(FT) - λ_eq) * τ_i),
    )
end

"""
    ConstantMicrophysicsTimescales(τ_cond, τ_sub)

The constant liquid and ice relaxation times (`condensation_evaporation_timescale`,
`sublimation_deposition_timescale`) of `sgs_microphysics_relaxation_time` for the
schemes other than 1M, and for 1M where `sgs_cloud_species_constant_timescales`
is positive. It broadcasts as a scalar, so it can be passed inside `@.`.
"""
@params struct ConstantMicrophysicsTimescales{FT}
    τ_cond::FT
    τ_sub::FT
end
Base.broadcastable(τ::ConstantMicrophysicsTimescales) = tuple(τ)

"""
    sgs_microphysics_relaxation_time(τ_params, thp, T, ρ, q_cloud, q_lcl, q_icl)

Phase-blended microphysics relaxation timescale `τ_mp`, the Damköhler-number
factor of `sgs_variance_fidelity`, at a point.

With `τ_params` the `CAP.microphysics_1m_params` of the 1M scheme,
the liquid and ice times are those of its condensation–evaporation and
deposition–sublimation processes at the state `(T, ρ, q_cloud, q_lcl, q_icl)`
(`cloud_species_relaxation_time`, with `q_cloud = q_tot − q_rai − q_sno` the
cloud-available water), so the factor follows the configured ice-formation
variant. With `τ_params` a `ConstantMicrophysicsTimescales`, they are the
constant parameters `condensation_evaporation_timescale` and
`sublimation_deposition_timescale`, the relaxation times of the 2M scheme: used
with every scheme except 1M, and with 1M where
`sgs_cloud_species_constant_timescales > 0`. Evaluated inside the fused column
loop of `set_covariance_cache!`.
"""
@inline sgs_microphysics_relaxation_time(
    τ::ConstantMicrophysicsTimescales,
    thp,
    T,
    ρ,
    q_cloud,
    q_lcl,
    q_icl,
) = sgs_microphysics_timescale(thp, T, τ.τ_cond, τ.τ_sub)
@inline sgs_microphysics_relaxation_time(cmp, thp, T, ρ, q_cloud, q_lcl, q_icl) =
    sgs_microphysics_timescale(
        thp,
        T,
        cloud_species_relaxation_time(
            cmp, thp, T, ρ, q_cloud, q_lcl, q_icl, TD.Liquid(),
        ),
        cloud_species_relaxation_time(cmp, thp, T, ρ, q_cloud, q_lcl, q_icl, TD.Ice()),
    )

# Precomputed-constant core of `truncated_gaussian_condensate`.
@inline function _truncated_gaussian_condensate_pre(mu_S, sigma_S, inv_sqrt2π)
    FT = typeof(mu_S)
    σ = max(FT(sigma_S), ϵ_numerics(FT))
    z = mu_S / σ
    φ = exp(-z^2 / 2) * inv_sqrt2π
    return max(zero(FT), mu_S * normal_cdf(z, φ) + σ * φ)
end

"""
    truncated_gaussian_condensate(mu_S, sigma_S)

Expected saturation excess `E[max(0, S)] = μ_S Φ(z) + σ_S φ(z)` with
`z = μ_S / σ_S` for a Gaussian saturation excess `S ~ N(μ_S, σ_S²)`.
"""
@inline function truncated_gaussian_condensate(mu_S, sigma_S)
    FT = typeof(mu_S)
    σ = max(FT(sigma_S), ϵ_numerics(FT))
    z = mu_S / σ
    φ = normal_pdf(z)
    return max(zero(FT), mu_S * normal_cdf(z, φ) + σ * φ)
end

@inline function _truncated_displacement_core(
    mu_S, sigma_S, c, s_trunc, cdf_neg_c, exp_neg_c2_half, Z_trunc, inv_sqrt2π,
)
    FT = typeof(mu_S)
    σ = max(sigma_S, ϵ_numerics(FT)) * s_trunc
    a = clamp(-mu_S / σ, -c, c)
    exp_a = exp(-a^2 / 2)
    I₀ = normal_cdf(-a, exp_a * inv_sqrt2π) - cdf_neg_c
    I₁ = (exp_a - exp_neg_c2_half) * inv_sqrt2π
    # `a >= c` returns zero: `cdf_neg_c` and `exp_neg_c2_half` can come from
    # the host, whose `exp` and `normal_cdf` differ by O(eps) from the device
    # and would leave a positive tail at `a == c`.
    return ifelse(a >= c, zero(FT), max(zero(FT), (mu_S * I₀ + σ * I₁) / Z_trunc))
end

@inline function _truncated_displacement_condensate_pre(
    mu_S,
    sigma_S,
    pre::_CovCFPrecomputed,
)
    pre.c_finite || return _truncated_gaussian_condensate_pre(mu_S, sigma_S, pre.inv_sqrt2π)
    return _truncated_displacement_core(
        mu_S, sigma_S, pre.c_trunc, pre.s_trunc, pre.cdf_neg_c,
        pre.exp_neg_c2_half, pre.Z_trunc, pre.inv_sqrt2π,
    )
end

"""
    truncated_displacement_scale(c)

Factor `s = (1 − 2c φ(c) / (2Φ(c) − 1))^(−1/2) ≥ 1` by which a standard normal
truncated to `[−c, c]` is stretched to keep unit variance; `1` for `c = Inf`.
"""
@inline function truncated_displacement_scale(c)
    FT = typeof(c)
    inv_sqrt2π = one(FT) / sqrt(FT(2) * FT(π))
    # Both arms of the `ifelse` are evaluated, so `c = Inf` is replaced before
    # the finite-`c` arm, where `c φ(c)` would be `Inf * 0`.
    c_finite = ifelse(isfinite(c), c, one(FT))
    φc = exp(-c_finite^2 / 2) * inv_sqrt2π
    Z = one(FT) - 2 * normal_cdf(-c_finite, φc)
    return ifelse(isfinite(c), sqrt(Z / (Z - 2 * c_finite * φc)), one(FT))
end

"""
    truncated_displacement_condensate(mu_S, sigma_S, c)

Expected saturation excess `E[max(0, S)]` for `S = μ_S + s σ_S x`, with the
displacement `x` standard normal truncated to `[−c, c]` and `s`
(`truncated_displacement_scale`) keeping the variance `σ_S²` of the covariance
closure. With `Z = Φ(c) − Φ(−c)` and `a = max(−c, −μ_S / (s σ_S))`,

    E[max(0, S)] = (μ_S (Φ(c) − Φ(a)) + s σ_S (φ(a) − φ(c))) / Z,

which is zero for `μ_S ≤ −s c σ_S`, where no displaced parcel reaches
saturation, and `μ_S` for `μ_S ≥ s c σ_S`. The displacement acts on the
linearized profiles, so the truncation bounds how far it extrapolates the
gradients. `c = Inf` returns `truncated_gaussian_condensate(μ_S, σ_S)` exactly.
The factors that depend on `c` alone keep the parameter's type.
"""
@inline function truncated_displacement_condensate(mu_S, sigma_S, c)
    FT, FT_c = typeof(mu_S), typeof(c)
    isfinite(c) || return truncated_gaussian_condensate(mu_S, sigma_S)
    inv_sqrt2π = one(FT) / sqrt(FT(2) * FT(π))
    exp_c = exp(-c^2 / 2)
    cdf_neg_c = normal_cdf(-c, exp_c * (one(FT_c) / sqrt(FT_c(2) * FT_c(π))))
    Z = one(c) - 2 * cdf_neg_c
    return _truncated_displacement_core(
        mu_S, sigma_S, c, truncated_displacement_scale(c),
        cdf_neg_c, exp_c, Z, inv_sqrt2π,
    )
end

@inline _equilibrium_condensate_pre(mu_S, sigma_S, lin, curv, pre::_CovCFPrecomputed) =
    iszero(curv) ?
    _truncated_displacement_condensate_pre(mu_S, sigma_S, pre) :
    displacement_condensate(mu_S, sigma_S, lin, curv)

"""
    equilibrium_condensate(mu_S, sigma_S, lin, curv, c)

Equilibrium condensate the SGS closures relax toward: the truncated-displacement
expectation `truncated_displacement_condensate(μ_S, σ_S, c)`, or, with nonzero
curvature `curv` (`sgs_variance_curvature`), the curvature-aware
`displacement_condensate(μ_S, σ_S, lin, curv)`, whose tail is bounded by the
quadratic where the curvature is negative. With `sgs_variance_curvature`, the
callers pass `c = Inf` (`equilibrium_condensate_truncation`), so a cell with
`curv = 0`, such as the bottom and top cells, has the Gaussian expectation, the
limit of the curvature-aware one as `curv → 0`.
"""
@inline equilibrium_condensate(mu_S, sigma_S, lin, curv, c) =
    iszero(curv) ? truncated_displacement_condensate(mu_S, sigma_S, c) :
    displacement_condensate(mu_S, sigma_S, lin, curv)

"""
    equilibrium_condensate_truncation(p)

Displacement truncation `c` passed to `equilibrium_condensate`: the parameter
`sgs_displacement_truncation`, or `Inf` with `sgs_variance_curvature`, whose
curvature-aware closure bounds the moist tail itself.
"""
@inline equilibrium_condensate_truncation(params, ::Val{curvature}) where {curvature} =
    let c = CAP.sgs_displacement_truncation(params)
        curvature ? oftype(c, Inf) : c
    end
equilibrium_condensate_truncation(p) =
    equilibrium_condensate_truncation(
        p.params,
        Val(hasproperty(p.precomputed, :ᶜdisp_S)),
    )

"""
    _gaussian_interval_moments(a, b)

Moments `(I₀, I₁, I₂) = ∫ₐᵇ (1, x, x²) φ(x) dx` of the standard normal
density over `[a, b]`, `a ≤ b`, with `I₁ = φ(a) − φ(b)` and
`I₂ = I₀ + a φ(a) − b φ(b)`; the products `x φ(x)` are taken as zero at
infinite limits.
"""
@inline function _gaussian_interval_moments(a, b)
    FT = typeof(a)
    inv_sqrt2π = one(FT) / sqrt(FT(2) * FT(π))
    φa = ifelse(isfinite(a), exp(-a^2 / 2) * inv_sqrt2π, zero(FT))
    φb = ifelse(isfinite(b), exp(-b^2 / 2) * inv_sqrt2π, zero(FT))
    I₀ = normal_cdf(b, φb) - normal_cdf(a, φa)
    I₁ = φa - φb
    I₂ = I₀ + ifelse(isfinite(a), a * φa, zero(FT)) -
         ifelse(isfinite(b), b * φb, zero(FT))
    return (I₀, I₁, I₂)
end

"""
    quadratic_condensate(mu_S, lin, curv)

Expected positive part `E[max(0, S)]` of the quadratic displacement model
without horizontal part, `S = μ_S + lin x + ½ curv (x² − 1)` with `x`
standard normal, in closed form. `S` is positive between the roots of the
quadratic for `curv < 0`, which bounds `S` by
`μ_S + (lin² + curv²)/(2|curv|)`, and outside them for `curv > 0`; a
curvature below `√ε (|lin| + |μ_S|)` is taken as zero, where the expectation
is `truncated_gaussian_condensate(μ_S, |lin|)`.
"""
@inline function quadratic_condensate(mu_S, lin, curv)
    FT = typeof(mu_S)
    l = FT(lin)
    c = FT(curv)
    small = abs(c) <= sqrt(eps(FT)) * (abs(l) + abs(mu_S))
    linear = truncated_gaussian_condensate(mu_S, abs(l))
    # Roots of ½ c x² + l x + m₀, with the stable form that keeps the root
    # that stays finite as c → 0 free of cancellation.
    m₀ = mu_S - c / 2
    D = l^2 - 2 * c * m₀
    s = sqrt(max(D, zero(FT)))
    r = -(l + copysign(s, l)) / 2
    r_safe = ifelse(r == zero(FT), one(FT), r)
    c_safe = ifelse(c == zero(FT), one(FT), c)
    x_lo = min(2 * r_safe / c_safe, m₀ / r_safe)
    x_hi = max(2 * r_safe / c_safe, m₀ / r_safe)
    (I₀, I₁, I₂) = _gaussian_interval_moments(x_lo, x_hi)
    inner = c / 2 * I₂ + l * I₁ + m₀ * I₀
    # Without real roots, the quadratic keeps one sign: nonnegative
    # everywhere for c > 0, so the expectation is the mean, and nonpositive
    # for c < 0.
    no_roots = ifelse(c > zero(FT), max(zero(FT), mu_S), zero(FT))
    quadratic = ifelse(
        D <= zero(FT),
        no_roots,
        max(zero(FT), ifelse(c < zero(FT), inner, mu_S - inner)),
    )
    return ifelse(small, linear, quadratic)
end

"""
    _gauss_hermite_10(FT)

Positive nodes `x_k` and weights `w_k`, `k = 1:5`, of the probabilists'
Gauss–Hermite rule of order 10, `∫ g(x) φ(x) dx ≈ Σ_k w_k (g(x_k) + g(−x_k))`.
"""
@inline function _gauss_hermite_10(::Type{FT}) where {FT}
    nodes = (
        FT(0.48493570751549964),
        FT(1.4659890943911615),
        FT(2.484325841638953),
        FT(3.5818234835519265),
        FT(4.859462828332313),
    )
    weights = (
        FT(0.34464233493201735),
        FT(0.13548370298026768),
        FT(0.01911158050077044),
        FT(0.0007580709343122166),
        FT(4.3106526307182725e-6),
    )
    return (nodes, weights)
end

"""
    _gauss_hermite_10_sum(g, FT)

`Σ_k w_k (g(x_k) + g(−x_k))` over the rule of `_gauss_hermite_10`, an
estimate of `E[g(x)]` for standard normal `x`.
"""
@inline function _gauss_hermite_10_sum(g::G, ::Type{FT}) where {G, FT}
    (nodes, weights) = _gauss_hermite_10(FT)
    # A loop keeps one copy of `g` in a GPU kernel; it adds the terms in order,
    # starting from -0, the exact identity of `+`.
    result = -zero(FT)
    for k in 1:5
        result += weights[k] * (g(nodes[k]) + g(-nodes[k]))
    end
    return result
end

"""
    _smoothing_bump(m, σ_h)

`truncated_gaussian_condensate(m, σ_h) − max(0, m)`: the change a Gaussian
part of width `σ_h` makes to the positive part of a mean excess `m`, a bump
of height `σ_h/√(2π)` around `m = 0` that decays like a Gaussian in `m/σ_h`.
"""
@inline _smoothing_bump(m, σ_h) =
    truncated_gaussian_condensate(m, σ_h) - max(zero(m), m)

"""
    VerticalCurvatureChange(mu_S, σ_h, lin, curv)

Functor `y ↦ Q(μ_S + σ_h y, lin, curv) − Q(μ_S + σ_h y, lin, 0)`, with `Q`
`quadratic_condensate`: the change the curvature makes to the closed-form
vertical model at the mean excess shifted by the horizontal part `σ_h y`.
"""
struct VerticalCurvatureChange{FT}
    mu_S::FT
    σ_h::FT
    lin::FT
    curv::FT
end
@inline function (f::VerticalCurvatureChange)(y)
    m = f.mu_S + f.σ_h * y
    return quadratic_condensate(m, f.lin, f.curv) -
           truncated_gaussian_condensate(m, abs(f.lin))
end

"""
    SmoothingBumpChange(mu_S, σ_h, lin, curv)

Functor `x ↦ b(μ_S + lin x + ½ curv (x² − 1)) − b(μ_S + lin x)`, with `b`
`_smoothing_bump` at width `σ_h`: the change the curvature makes to the
horizontal smoothing of the vertical model at the displacement `x`.
"""
struct SmoothingBumpChange{FT}
    mu_S::FT
    σ_h::FT
    lin::FT
    curv::FT
end
@inline function (f::SmoothingBumpChange)(x)
    m_lin = f.mu_S + f.lin * x
    m_curv = m_lin + f.curv * (x^2 - 1) / 2
    return _smoothing_bump(m_curv, f.σ_h) - _smoothing_bump(m_lin, f.σ_h)
end

"""
    _curvature_correction(mu_S, lin, curv, σ_h)

Change `E[max(0, S_curv)] − E[max(0, S_lin)]` of the expected positive part
between the quadratic `S_curv = μ_S + lin x + ½ curv (x² − 1) + h` and the
linear `S_lin = μ_S + lin x + h`, `x ~ N(0, 1)`, `h ~ N(0, σ_h²)`, by a
10-point Gauss–Hermite rule in whichever of the two variables has the
narrower spread, so that the integrand it samples is smooth on the scale of
the rule:

  - vertical part dominant (`σ_h ≤ |lin|`): the rule runs over `h`, and the
    `x` integral is the closed form `quadratic_condensate(μ_S + h, lin, curv)`
    (`VerticalCurvatureChange`);
  - horizontal part dominant (`σ_h ≥ 3 |lin|`): the rule runs over `x`, on the
    change of the smoothing `_smoothing_bump` that `h` adds to the closed-form
    vertical model (`SmoothingBumpChange`);

with a linear blend of the two between. Both estimates vanish identically
for `curv = 0`, and the first is exact for `σ_h = 0`. Against brute-force
integration over means from `−2.5 σ_S` to `σ_S` and `|curv|` up to `3 σ_S`,
the error of the expectation is below 0.1 % in the median and below 3 % for
nine states in ten; the largest, about 25 %, lie in the subsaturated tail
where the linear vertical part vanishes and the curvature term holds half of
the variance.
"""
@inline function _curvature_correction(mu_S, lin, curv, σ_h)
    FT = typeof(mu_S)
    ratio = σ_h / max(abs(lin), ϵ_numerics(FT))
    w_x = clamp((ratio - 1) / 2, zero(FT), one(FT))
    # Each branch skips the ten closed-form evaluations of a rule whose
    # weight is zero.
    over_h = if w_x < one(FT)
        _gauss_hermite_10_sum(VerticalCurvatureChange(mu_S, σ_h, lin, curv), FT)
    else
        zero(FT)
    end
    over_x = if w_x > zero(FT)
        quadratic_condensate(mu_S, lin, curv) -
        truncated_gaussian_condensate(mu_S, abs(lin)) +
        _gauss_hermite_10_sum(SmoothingBumpChange(mu_S, σ_h, lin, curv), FT)
    else
        zero(FT)
    end
    return w_x * over_x + (one(FT) - w_x) * over_h
end

"""
    displacement_condensate(mu_S, sigma_S, lin, curv)

Expected saturation excess `E[max(0, S)]` under the vertical displacement
acting on the curved profile of the saturation excess,

    S = μ_S + lin x + ½ curv (x² − 1) + h,   x ~ N(0, 1),  h ~ N(0, σ_h²),

with `(lin, curv)` from `displacement_curvature_coefficients` and the
horizontal part `σ_h² = σ_S² − lin² − curv²/2`, so that the variance of `S`
is the `σ_S²` of the covariance closure, which the cloud fraction and the
Lagrange multiplier of the actual condensate use. Where the vertical part
alone, `lin² + curv²/2`, exceeds `σ_S²` (the σ_q bound of
`set_covariance_cache!`), the displacement is shortened by the factor `s`
with `s² lin² + s⁴ curv²/2 = σ_S²`, which scales `lin` by `s` and `curv` by
`s²` and leaves no horizontal part.

The result is the truncated-Gaussian expectation of the linear model,
`truncated_gaussian_condensate(μ_S, √(lin² + σ_h²))`, plus the change the
curvature makes to it (`_curvature_correction`, with the vertical model in
closed form, `quadratic_condensate`), so `curv = 0` returns
`truncated_gaussian_condensate(μ_S, σ_S)` exactly, and for `curv < 0` with
`σ_h = 0` the moist tail is bounded by the maximum
`μ_S + (lin² + curv²)/(2|curv|)` of the quadratic, the largest saturation
excess the displaced profile reaches.
"""
@inline function displacement_condensate(mu_S, sigma_S, lin, curv)
    FT = typeof(mu_S)
    σ = max(FT(sigma_S), ϵ_numerics(FT))
    gaussian = truncated_gaussian_condensate(mu_S, σ)
    # The Gaussian expectation is the exact result without curvature, and the
    # early return skips the two Gauss–Hermite rules there.
    curv == zero(FT) && return gaussian
    v_lin = FT(lin)^2
    v_curv = FT(curv)^2 / 2
    # `s² = u` solves `v_curv u² + v_lin u = σ²`, in the form that stays
    # finite as either coefficient vanishes.
    u = 2 * σ^2 / (v_lin + sqrt(v_lin^2 + 4 * v_curv * σ^2))
    s² = min(one(FT), u)
    l = sqrt(s²) * FT(lin)
    c = s² * FT(curv)
    σ_h = sqrt(max(σ^2 - l^2 - c^2 / 2, zero(FT)))
    linear = truncated_gaussian_condensate(mu_S, sqrt(l^2 + σ_h^2))
    return max(zero(FT), linear + _curvature_correction(mu_S, l, c, σ_h))
end

# Shared core of `sgs_variance_fidelity` and `_cov_cache_scalar_step` given
# precomputed `c_d * sqrt(max(tke, 0))` and equilibrium condensate `q_c_eq`.
@inline function _sgs_variance_fidelity_given_eq(
    A, τ_mp, c_d_sqrt_tke, l_mix, w_eq, q_c_actual, q_c_eq, q_min,
)
    FT = typeof(c_d_sqrt_tke)
    inv_τ_turb = c_d_sqrt_tke / max(l_mix, one(FT))
    # The Damköhler number is zero in quiescent air (`inv_τ_turb = 0`) even
    # where `τ_mp` is infinite (a disabled process), so `α_Da → 1` there
    # with no `Inf · 0`.
    Da = ifelse(
        inv_τ_turb > zero(FT),
        FT(A) * FT(τ_mp) * inv_τ_turb,
        zero(FT),
    )
    α_Da = one(FT) / (one(FT) + Da)
    r = (FT(q_c_actual) + FT(q_min)) / (q_c_eq + FT(q_min))
    w = FT(w_eq)
    α_eq = r / (w + (one(FT) - w) * r)
    return α_Da * α_eq
end

"""
    sgs_variance_fidelity(
        A, τ_mp, c_d, tke, l_mix, w_eq, q_c_actual, mu_S, sigma_S, q_min,
        lin = 0, curv = 0, c = Inf32,
    )

Local SGS variance fidelity `α = α_Da · α_eq` for the condensate
reconstruction `E[max(0, λ + α·S′)] = q_c`.

  - Damköhler factor
    `α_Da = 1 / (1 + A · τ_mp · c_d · √TKE / max(l_mix, 1 m))`:
    quiescent (TKE → 0) → 1, also for an infinite `τ_mp` (a disabled
    process); well-mixed → 0.
  - Equilibrium-ratio modulator `α_eq = r / (w_eq + (1 − w_eq) r)` with
    `r = (q_c_actual + q_min) / (q_c_eq + q_min)` and `q_c_eq` the expected
    saturation excess under the SGS PDF (always ≥ 0 even for subsaturated
    means): `equilibrium_condensate(μ_S, σ_S, lin, curv, c)`, the expectation
    under the displacement truncated at `c` standard deviations, or, with
    nonzero displacement coefficients `lin`, `curv`, the curvature-aware
    `displacement_condensate(μ_S, σ_S, lin, curv)`, the same target the
    condensate relaxes toward.
"""
@inline function sgs_variance_fidelity(
    A, τ_mp, c_d, tke, l_mix, w_eq, q_c_actual, mu_S, sigma_S, q_min,
    lin = zero(mu_S), curv = zero(mu_S), c = Inf32,
)
    FT = typeof(tke)
    q_c_eq =
        equilibrium_condensate(FT(mu_S), FT(sigma_S), FT(lin), FT(curv), c)
    return _sgs_variance_fidelity_given_eq(
        A, τ_mp, FT(c_d) * sqrt(max(tke, zero(FT))), l_mix,
        w_eq, q_c_actual, q_c_eq, q_min,
    )
end

# Blend equilibrium fidelity `α_eq` toward the updraft fidelity `α_up` with
# weight `W`. Shared by `updraft_variance_fidelity` and
# `_cov_cache_scalar_step`.
@inline function _sgs_blend_updraft_fidelity(
    α_eq, q_c_up, σ_S, W, c_u, α_min, α_max,
)
    FT = typeof(α_eq)
    α_up = clamp(FT(c_u) * q_c_up / σ_S, FT(α_min), FT(α_max))
    return ifelse(W > zero(FT), (one(FT) - W) * α_eq + W * α_up, α_eq)
end

"""
    _sgs_horiz_variance_share(
        ℓ_h_q², ℓ_h_θ², ℓ_h_θq, inv_q, inv_θ, inv_θq,
        γ, ∂T_∂θ, q′q′_raw, q_rel_cap², σ_S, diag_corr, corr_fallback,
    )

Fraction `f_h = σ_{h,S}² / σ_S² ∈ [0, 1]` of the linearized saturation-excess
variance carried by horizontal subgrid gradients after applying the moisture
cap scaling `s_q² = min(1, q_rel_cap² / q′q′_raw)`. Returns `0` identically when
horizontal gradients or `ℓ_h_q²` vanish (such as in 1D SCM).
"""
@inline function _sgs_horiz_variance_share(
    ℓ_h_q²::FT,
    ℓ_h_θ²::FT,
    ℓ_h_θq::FT,
    inv_q::FT,
    inv_θ::FT,
    inv_θq::FT,
    γ::FT,
    ∂T_∂θ::FT,
    q′q′_raw::FT,
    q_rel_cap²::FT,
    σ_S::FT,
    diag_corr::Bool,
    corr_fallback::FT,
) where {FT}
    z = zero(FT)
    ℓ_h_q² > z || return z
    s_q² =
        q′q′_raw > q_rel_cap² ? (q_rel_cap² / max(q′q′_raw, floatmin(FT))) : one(FT)
    q_h² = max(s_q² * ℓ_h_q² * inv_q, z)
    T_h² = max((∂T_∂θ * ∂T_∂θ) * ℓ_h_θ² * inv_θ, z)
    Tq_h =
        diag_corr ? (sqrt(s_q²) * ∂T_∂θ * ℓ_h_θq * inv_θq) :
        (corr_fallback * sqrt(q_h² * T_h²))
    var_h_S = max(q_h² - FT(2) * γ * Tq_h + (γ * γ) * T_h², z)
    var_h_S > z || return z
    return clamp(var_h_S / max(σ_S * σ_S, var_h_S, floatmin(FT)), z, one(FT))
end

"""
    _sgs_horiz_bl_inv_gates(Π_LTS, Π_0, ΔΠ_0, Π_5)

Boundary-layer height gate `G_bl(Π_5)` and lower-tropospheric stability gate
`G_inv(Π_LTS)` shared by `S1` attenuation and `S1-v2c` `f_neq` relaxation.
"""
@inline function _sgs_horiz_bl_inv_gates(
    Π_LTS::FT,
    Π_0::FT,
    ΔΠ_0::FT,
    Π_5::FT,
) where {FT}
    one_FT = one(FT)
    G_bl = one_FT - _sgs_smoothstep5((Π_5 - FT(0.25)) / FT(0.15))
    G_inv = ΔΠ_0 > zero(FT) ? _sgs_smoothstep5((Π_LTS - Π_0) / ΔΠ_0) : one_FT
    return (G_bl, G_inv)
end

@inline function _sgs_horiz_noneq_relax(
    f_neq::FT,
    c_neq::FT,
    f_h::FT,
    G_bl::FT,
    G_inv::FT,
) where {FT}
    (c_neq > zero(FT) && f_h > zero(FT)) || return f_neq
    return f_neq + c_neq * f_h * G_bl * G_inv * (one(FT) - f_neq)
end

@inline function _sgs_inv_noneq_relax(
    f_neq::FT,
    c_neq_reg::FT,
    G_bl::FT,
    G_inv_reg::FT,
) where {FT}
    z = zero(FT)
    c_neq_reg > z || return f_neq
    gate = G_bl * G_inv_reg
    gate > z || return f_neq
    return f_neq + c_neq_reg * gate * (one(FT) - f_neq)
end

@inline function _sgs_horiz_fidelity_factor_given_gates(
    c_h::FT,
    f_h::FT,
    λ_env::FT,
    w_st_share::FT,
    G_bl::FT,
    G_inv::FT,
    use_updraft_gate::Bool = false,
    W_up_raw::FT = one(FT),
    use_stratiform_weight::Bool = true,
) where {FT}
    one_FT = one(FT)
    (c_h > zero(FT) && f_h > zero(FT)) || return one_FT
    w_st = ifelse(use_stratiform_weight, clamp(w_st_share, zero(FT), one_FT), one_FT)
    gate = clamp(λ_env, zero(FT), one_FT) * w_st * G_bl * G_inv
    if use_updraft_gate
        gate *= clamp(W_up_raw, zero(FT), one_FT)
    end
    g_h = one_FT - c_h * gate
    return sqrt((one_FT - f_h) + (g_h * g_h) * f_h)
end

"""
    _sgs_horiz_fidelity_factor(c_h, f_h, λ_env, w_st_share, Π_LTS, Π_0, ΔΠ_0, Π_5)
    _sgs_horiz_fidelity_factor(c_h, f_h, λ_env, w_st_share, Π_LTS, Π_0, ΔΠ_0, Π_5,
                               use_updraft_gate, W_up_raw,
                               use_stratiform_weight = true)

Anisotropic horizontal equilibrium-fidelity factor
`√((1 − f_h) + g_h² f_h) ∈ [1 − c_h, 1]` modulating `α_eq` in lower-tropospheric
warm stratiform clouds (`G_bl(Π_5)`, `G_inv(Π_LTS)`, `λ_env`, `w_st_share` when
`use_stratiform_weight` is `true`, else `1`, and optionally
`G_up = clamp(W_up_raw, 0, 1)`). Returns `1` identically when `c_h ≤ 0` or
`f_h ≤ 0` (1D SCM and small `Δx_h`).
"""
@inline function _sgs_horiz_fidelity_factor(
    c_h::FT,
    f_h::FT,
    λ_env::FT,
    w_st_share::FT,
    Π_LTS::FT,
    Π_0::FT,
    ΔΠ_0::FT,
    Π_5::FT,
    use_updraft_gate::Bool = false,
    W_up_raw::FT = one(FT),
    use_stratiform_weight::Bool = true,
) where {FT}
    (c_h > zero(FT) && f_h > zero(FT)) || return one(FT)
    G_bl, G_inv = _sgs_horiz_bl_inv_gates(Π_LTS, Π_0, ΔΠ_0, Π_5)
    return _sgs_horiz_fidelity_factor_given_gates(
        c_h, f_h, λ_env, w_st_share, G_bl, G_inv,
        use_updraft_gate, W_up_raw, use_stratiform_weight,
    )
end

@inline function _updraft_stratiform_share_weight(
    φ_ref::FT,
    aq::FT,
    a::FT,
    q_c_env::FT,
) where {FT}
    a_0 = max(zero(FT), one(FT) - a)
    q_c_0 = max(zero(FT), q_c_env)
    φ_up = aq / max(aq + a_0 * q_c_0, floatmin(FT))
    return one(FT) - min(one(FT), φ_up / φ_ref)
end

"""
    _updraft_fidelity_coeff(
        c_u_conv, c_u_strat, φ_ref, aq, a, q_c_env, T_mean,
        [T_warm_start, T_warm_end, inv_blend],
    )

Effective updraft-fidelity coefficient with stratiform weight
`w_st = (1 − min(1, φ_up / φ_ref)) w_warm`, updraft condensate share
`φ_up = aq / (aq + (1 − a) q_c,env)`, and warm-cloud ramp
`w_warm = clamp((T_mean − T_warm_start) / (T_warm_end − T_warm_start), 0, 1)`.
Blends linearly in `c_u` (`c_u,conv + (c_u,strat − c_u,conv) w_st`) when
`inv_blend == false`, or linearly in `1 / c_u`
(`1 / (1 / c_u,conv + (1 / c_u,strat − 1 / c_u,conv) w_st)`) when
`inv_blend == true`. Returns `c_u,conv` directly when `c_u,strat == c_u,conv`.
"""
@inline function _updraft_fidelity_coeff(
    c_u_conv,
    c_u_strat,
    φ_ref,
    aq,
    a,
    q_c_env,
    T_mean,
    T_warm_start = typeof(T_mean)(263.15),
    T_warm_end = typeof(T_mean)(273.15),
    inv_blend::Bool = false,
)
    FT = typeof(T_mean)
    c_u_strat == c_u_conv && return FT(c_u_conv)
    w_warm = clamp(
        (T_mean - FT(T_warm_start)) / (FT(T_warm_end) - FT(T_warm_start)),
        zero(FT),
        one(FT),
    )
    w_st =
        _updraft_stratiform_share_weight(FT(φ_ref), FT(aq), FT(a), FT(q_c_env)) *
        w_warm
    if inv_blend
        inv_conv = inv(max(FT(c_u_conv), floatmin(FT)))
        inv_strat = inv(max(FT(c_u_strat), floatmin(FT)))
        return inv(inv_conv + (inv_strat - inv_conv) * w_st)
    end
    return FT(c_u_conv) + (FT(c_u_strat) - FT(c_u_conv)) * w_st
end

"""
    updraft_variance_fidelity(
        α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
        thermo_params, microphysics_model, turbconv_params, σ_abs,
        c_u, α_min, α_max, [λ_env, f_neq],
        [c_u_strat, φ_ref, q_c_env, T_mean, T_warm_start, T_warm_end, inv_blend],
    )

Variance fidelity of the updraft rule (`sgs_variance_fidelity_model: updraft`):
the width `α σ_S` of the environment's condensate ramp is set by the in-cloud
condensate of the updrafts,

    α_up = clamp(c_u,eff q_c,up / σ_S, α_min, α_max),    q_c,up = Σ a_j q_c,j / Σ a_j f_j,

with `a_j` the area, `q_c,j = q_lcl + q_icl` the condensate and `f_j` the cloud
cover (`_updraft_cloud_fraction`) of updraft `j`, `c_u,eff` from
`_updraft_fidelity_coeff`, and `α_max = 1 / (1 − w_eq)`
the bound of the equilibrium rule. The result is `(1 − W) α + W α_up`, with

    W = (Σ a_j f_j L_j / Σ a_j) λ_env f_neq,

`L_j` the lower area limiter factor of EDMF (`lower_area_limiter_factor`, `0` at
the minimum area): `α` is unchanged without cloudy updrafts, and updrafts held
at the minimum area by the limiters carry no weight. The rule's premise is that
the environment cloud is detrained updraft air, whose spread follows the updraft
condensate; the last two factors restrict it to that cloud:

  - `f_neq ∈ [0, 1]` (`env_detrained_condensate_fraction`, the marker of the
    environment autoconversion) is the fraction of the environment condensate
    in excess of what the environment's own fluctuations hold in equilibrium,
    i.e., the condensate supplied from outside that equilibrium, such as by
    detrainment. Environment cloud in equilibrium with its own fluctuations
    (`f_neq = 0`) keeps the equilibrium fidelity, whatever the updrafts hold.
  - `λ_env = q_lcl / (q_lcl + q_icl)` is the liquid fraction of the environment
    condensate (`TD.liquid_fraction`, which falls back to the freezing switch
    without condensate): `c_u` is calibrated on warm liquid cloud, so glaciated
    environment cloud (anvils, cirrus) keeps the equilibrium fidelity.

Both default to 1, which gives `W = Σ a_j f_j L_j / Σ a_j`.
"""
@inline function updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max,
    λ_env, f_neq,
    c_u_strat, φ_ref, q_c_env, T_mean,
    T_warm_start, T_warm_end, inv_blend::Bool,
    c_h = zero(typeof(α)),
    f_h = zero(typeof(α)),
    Π_lts = zero(typeof(α)),
    Π_0 = zero(typeof(α)),
    ΔΠ_0 = zero(typeof(α)),
    Π_5 = zero(typeof(α)),
    c_neq = zero(typeof(α)),
    use_horiz_updraft_gate::Bool = false,
    use_horiz_stratiform_weight::Bool = true,
    c_neq_reg = zero(typeof(α)),
    Π_0_reg = zero(typeof(α)),
    ΔΠ_0_reg = zero(typeof(α)),
)
    FT = typeof(α)
    terms = unrolled_map(
        (sgsʲ, ρʲ, Tʲ, q_totʲ, q_liqʲ, q_iceʲ) -> _cloudy_updraft_terms(
            sgsʲ,
            draft_area(sgsʲ.ρa, ρʲ),
            _updraft_cloud_fraction(
                thermo_params, Tʲ, ρʲ, q_totʲ, q_liqʲ, q_iceʲ,
                sgsʲ.q_lcl, sgsʲ.q_icl, σ_abs, microphysics_model,
            ),
            turbconv_params,
        ),
        sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs,
    )
    (af, aq, afL, a) = unrolled_reduce(
        (x, y) -> (x[1] + y[1], x[2] + y[2], x[3] + y[3], x[4] + y[4]),
        terms,
    )
    σ_S = max(FT(sigma_S), ϵ_numerics(FT))
    c_u_eff = _updraft_fidelity_coeff(
        FT(c_u), FT(c_u_strat), FT(φ_ref), aq, a, FT(q_c_env), FT(T_mean),
        FT(T_warm_start), FT(T_warm_end), inv_blend,
    )
    w_st_share = _updraft_stratiform_share_weight(
        FT(φ_ref), aq, a, FT(q_c_env),
    )
    W_up_raw = afL / max(a, floatmin(FT))
    G_bl, G_inv = _sgs_horiz_bl_inv_gates(
        FT(Π_lts), FT(Π_0), FT(ΔΠ_0), FT(Π_5),
    )
    α_eff =
        α * _sgs_horiz_fidelity_factor_given_gates(
            FT(c_h), FT(f_h), FT(λ_env), w_st_share, G_bl, G_inv,
            use_horiz_updraft_gate, W_up_raw, use_horiz_stratiform_weight,
        )
    f_neq_1 = _sgs_horiz_noneq_relax(
        FT(f_neq), FT(c_neq), FT(f_h), G_bl, G_inv,
    )
    f_neq_eff = if FT(c_neq_reg) > zero(FT)
        G_bl_reg, G_inv_reg = _sgs_horiz_bl_inv_gates(
            FT(Π_lts), FT(Π_0_reg), FT(ΔΠ_0_reg), FT(Π_5),
        )
        _sgs_inv_noneq_relax(f_neq_1, FT(c_neq_reg), G_bl_reg, G_inv_reg)
    else
        f_neq_1
    end
    q_c_up = aq / max(af, floatmin(FT))
    W =
        W_up_raw *
        clamp(FT(λ_env), zero(FT), one(FT)) *
        clamp(f_neq_eff, zero(FT), one(FT))
    return _sgs_blend_updraft_fidelity(α_eff, q_c_up, σ_S, W, c_u_eff, α_min, α_max)
end
@inline updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max,
    λ_env = one(typeof(α)), f_neq = one(typeof(α)),
) = updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max, λ_env, f_neq,
    c_u, one(typeof(α)), zero(typeof(α)), zero(typeof(α)),
    typeof(α)(263.15), typeof(α)(273.15), false,
)
@inline updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max,
    c_u_strat, φ_ref, q_c_env, T_mean,
) = updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max, one(typeof(α)), one(typeof(α)),
    c_u_strat, φ_ref, q_c_env, T_mean,
    typeof(α)(263.15), typeof(α)(273.15), false,
)
@inline updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max,
    c_u_strat, φ_ref, q_c_env, T_mean,
    T_warm_start, T_warm_end, inv_blend::Bool,
) = updraft_variance_fidelity(
    α, sgsʲs, ρʲs, Tʲs, q_totʲs, q_liqʲs, q_iceʲs, sigma_S,
    thermo_params, microphysics_model, turbconv_params, σ_abs,
    c_u, α_min, α_max, one(typeof(α)), one(typeof(α)),
    c_u_strat, φ_ref, q_c_env, T_mean,
    T_warm_start, T_warm_end, inv_blend,
)

# For one updraft of area `a_raw = ρa/ρʲ` and cloud cover `f`:
# `(a f, a q_c, a f L, a)`, with `a = max(0, a_raw)`,
# `q_c = max(0, q_lcl + q_icl)`, and `L` the lower area limiter factor.
@inline function _cloudy_updraft_terms(sgsʲ, a_raw, f, turbconv_params)
    FT = typeof(f)
    a = max(zero(FT), FT(a_raw))
    q_c = max(zero(FT), FT(sgsʲ.q_lcl) + FT(sgsʲ.q_icl))
    L = lower_area_limiter_factor(a, turbconv_params)
    return (a * f, a * q_c, a * f * L, a)
end

"""
    _compute_z(C)

Compute the normalised threshold `z` that satisfies the truncated-Gaussian
condensate relation `C = z·Φ(z) + φ(z)` via two Newton steps seeded with an
analytic initial guess.

`C = q_c / σ_eff` is the normalised condensate; the caller is responsible
for computing it (typically with `σ_eff = α · σ_S` or `σ_eff = σ_aug` for
the smooth-floored CF formula) so this helper stays free of parameter-
dependent logic.

Accuracy: the residual `z·Φ(z) + φ(z) − C` after two steps is below 0.7 %
of `C` for `C ≥ 0.05` and below 4 % for `C ≥ 0.01`; a single step leaves
7–36 % in that range. Because the relation is convex, each Newton iterate
overshoots `z` from above, so the (small) remaining error biases `Φ(z)`
high.
"""
@inline function _compute_z(C)
    FT = typeof(C)
    inv_sqrt2π = one(FT) / sqrt(FT(2) * FT(π))

    # 1. Initial guess: Φ(z₀) = tanh(1.35 · C).
    Φz0 = tanh(FT(1.35) * C)
    # Upper bound must be representably less than 1: 1 - eps(FT) is the
    # largest Float strictly below 1, avoiding normal_cdf_inv(1) → log(0) → NaN.
    Φz0_safe = clamp(Φz0, ϵ_numerics(FT), one(FT) - eps(FT))

    # z₀ = Φ⁻¹(Φz0) via A&S 26.2.22
    z0 = normal_cdf_inv(Φz0_safe)

    # 2. First Newton step: z₁ = (C − φ(z₀)) / Φ(z₀)
    φz0 = exp(-z0^2 / 2) * inv_sqrt2π
    z1 = (C - φz0) / Φz0_safe

    # 3. Second Newton step. Applied only where Φ(z₁) is above
    # the ϵ_numerics clamp; below that (z₁ ≲ −7 at Float32) the clamped
    # denominator corrupts the ratio φ(z₁)/Φ(z₁), and the result is
    # condensate- and cloud-free to machine precision either way.
    φz1 = exp(-z1^2 / 2) * inv_sqrt2π
    Φz1 = normal_cdf(z1, φz1)
    z2 = (C - φz1) / max(Φz1, ϵ_numerics(FT))
    return ifelse(Φz1 > ϵ_numerics(FT), z2, z1)
end

"""
    CloudFractionFloor{FT}

Floors of the augmented saturation-excess width `σ_aug` of the cloud-fraction
closure (`_sgs_augmented_sigma`). It broadcasts as a scalar, so the two floors
enter a cloud-fraction kernel as one argument.

# Fields

  - `σ_abs`: Absolute floor (`cloud_fraction_sigma_abs`) [kg/kg].
  - `ε_rel`: Floor as a fraction of the subsaturation deficit
    (`cloud_fraction_eps_rel`) [-].
"""
@params struct CloudFractionFloor{FT}
    σ_abs::FT
    ε_rel::FT
end
Base.broadcastable(σ_floor::CloudFractionFloor) = tuple(σ_floor)

"""
    cloud_fraction_floor(params)

The `CloudFractionFloor` of the model parameters `params`.
"""
cloud_fraction_floor(params) = CloudFractionFloor(
    CAP.cloud_fraction_sigma_abs(params),
    CAP.cloud_fraction_eps_rel(params),
)

"""
    _sgs_augmented_sigma(sigma_S, α, σ_floor, δ_sub)

Augmented saturation-excess standard deviation of the cloud-fraction closure
[kg/kg],

    σ_aug = sqrt((α · σ_S)² + (ε_rel · δ_sub)² + σ_abs²),

floored at `ϵ_numerics(FT)`. Called from `_compute_cloud_fraction`.

`σ_S` is the saturation-excess width from the resolved gradients, scaled by
the variance fidelity `α`; `δ_sub = max(0, −μ_S)` is the subsaturation deficit
of the cloud-available water; and the `CloudFractionFloor` `σ_floor` holds the
floors `σ_abs` and `ε_rel`.

The absolute floor keeps the width finite where `σ_S` vanishes. The deficit
floor sets the width where `α · σ_S < ε_rel · δ_sub`, and bounds the
normalized condensate of subsaturated air by `q_c / (ε_rel · δ_sub)`, so its
cover vanishes with its condensate where `α · σ_S` shrinks with `q_c`
(`sgs_variance_fidelity`). The deficit term and its first derivative in `μ_S`
vanish at saturation. The microphysics nodes keep the ramp width `α · σ_S`
(`_compute_sgs_moments`).
"""
@inline function _sgs_augmented_sigma(sigma_S, α, σ_floor::CloudFractionFloor, δ_sub)
    FT = typeof(sigma_S)
    σ_var = FT(α) * FT(sigma_S)
    σ_floor_sq = (FT(σ_floor.ε_rel) * FT(δ_sub))^2 + FT(σ_floor.σ_abs)^2
    return max(sqrt(σ_var^2 + σ_floor_sq), ϵ_numerics(FT))
end

# Cloud fraction core of `_compute_cloud_fraction` given precomputed `q_c_eq`
# and zero-condensate fallback `cf_zero`.
@inline function _compute_cloud_fraction_given_eq(
    q_c,
    mu_S,
    sigma_S,
    α,
    σ_floor,
    q_c_eq,
    cf_zero,
)
    FT = typeof(mu_S)
    FT(q_c) <= zero(FT) && return cf_zero
    δ_sub = max(zero(FT), -FT(mu_S))
    σ_aug = _sgs_augmented_sigma(FT(sigma_S), α, σ_floor, δ_sub)
    q_c_eq_part = min(FT(q_c), FT(q_c_eq))
    q_c_neq_part = max(zero(FT), FT(q_c) - FT(q_c_eq))
    σ_neq = sqrt(σ_aug^2 + δ_sub^2)
    return normal_cdf(_compute_z(q_c_eq_part / σ_aug + q_c_neq_part / σ_neq))
end

"""
    _compute_cloud_fraction(
        q_c, mu_S, sigma_S, α, σ_floor,
        lin = zero(mu_S), curv = zero(mu_S), c = oftype(mu_S, 3),
    )

Cloud fraction `CF = Φ(z)` [-] of a subdomain holding condensate `q_c`, where
`z` solves the truncated-Gaussian condensate relation `C = z·Φ(z) + φ(z)`
(`_compute_z`) for the normalized condensate

    C = min(q_c, q_c_eq) / σ_aug + max(0, q_c − q_c_eq) / √(σ_aug² + δ_sub²).

Here `δ_sub = max(0, −μ_S)` is the subsaturation deficit,
`σ_aug = _sgs_augmented_sigma(sigma_S, α, σ_floor, δ_sub)` the augmented width
with the floors of the `CloudFractionFloor` `σ_floor`, and
`q_c_eq = equilibrium_condensate(mu_S, sigma_S, lin, curv, c)` the condensate
that the subdomain's own saturation-excess fluctuations support.

Condensate up to `q_c_eq` is normalized by `σ_aug`. In subsaturated air,
`q_c_eq` vanishes faster than `σ_S` as the deficit grows, so at full variance
fidelity (`α = 1`) this part stays patchy on its own; where `α · σ_S` shrinks
with the condensate, the deficit floor of `σ_aug` keeps it patchy.

The excess `max(0, q_c − q_c_eq)`, such as condensate detrained into
subsaturated air, is normalized by `√(σ_aug² + δ_sub²)`: filling the clear
fraction at mean deficit `δ_sub` takes condensate of that order, so the excess
covers less area than the same amount of equilibrium condensate. The sum
amounts to one effective width `σ_eff = q_c / C`, the condensate-weighted
harmonic mean of the two widths, over which the truncated-Gaussian relation
spreads the whole condensate. Where `q_c ≤ q_c_eq` or `μ_S ≥ 0`, `C` reduces
to `q_c / σ_aug`. Without condensate, the cloud fraction is
`Φ(_compute_z(0))`, zero to rounding.
"""
@inline function _compute_cloud_fraction(
    q_c,
    mu_S,
    sigma_S,
    α,
    σ_floor,
    lin = zero(mu_S),
    curv = zero(mu_S),
    c = oftype(mu_S, 3),
)
    FT = typeof(mu_S)
    cf_zero = normal_cdf(_compute_z(zero(FT)))
    FT(q_c) <= zero(FT) && return cf_zero
    q_c_eq =
        equilibrium_condensate(FT(mu_S), FT(sigma_S), FT(lin), FT(curv), c)
    return _compute_cloud_fraction_given_eq(
        q_c, mu_S, sigma_S, α, σ_floor, q_c_eq, cf_zero,
    )
end

"""
    _compute_cloud_fraction(
        thermo_params, T, ρ, q_tot, q_liq, q_ice,
        sgs_quad, T′T′, q′q′, corr_Tq, α, σ_floor, c,
    )

Fused overload for the Picard iterates of `set_quadrature_cloud_fraction!`.

`μ_S` and `σ_S` come from `_sgs_saturation_moments` at the cloud-available
water `q_tot` (total water less precipitation), and the cloud fraction from the
scalar method with zero displacement coefficients and the displacement
truncation `c` (`equilibrium_condensate_truncation`), in one broadcast kernel,
so the moments are never materialized to a `Field`. After the Picard
iteration, `set_sgs_moments_and_cloud_fraction!` evaluates the final cloud
fraction with the curvature-aware coefficients where they are configured.
"""
@inline function _compute_cloud_fraction(
    thermo_params,
    T,
    ρ,
    q_tot,
    q_liq,
    q_ice,
    sgs_quad,
    T′T′,
    q′q′,
    corr_Tq,
    α,
    σ_floor,
    c,
)
    q_c = q_liq + q_ice
    FT = typeof(q_c)
    q_c <= zero(FT) && return normal_cdf(_compute_z(zero(FT)))
    moments = _sgs_saturation_moments(
        thermo_params, ρ, T, q_tot, sgs_quad, T′T′, q′q′, corr_Tq,
    )
    return _compute_cloud_fraction(
        q_c, moments.mu_S, moments.sigma_S, α, σ_floor,
        zero(moments.mu_S), zero(moments.mu_S), c,
    )
end

# SGS moments `(; sigma_S, λ_lagrange, λ_eq)` given precomputed `sigma_S` and
# equilibrium condensate `q_c_eq`. Shared by `_compute_sgs_moments` and
# `_cov_cache_cf_edmf_point!`.
@inline function _sgs_moments_given_eq(
    q_c, mu_S_cloud, sigma_S, α, q_c_eq, curv, c,
)
    FT = typeof(sigma_S)
    λ_lagrange = _continuous_lagrange(q_c, max(α * sigma_S, ϵ_numerics(FT)))
    λ_eq_fit = _continuous_lagrange(q_c_eq, sigma_S)
    λ_eq_trunc = ifelse(
        isinf(c),
        mu_S_cloud,
        ifelse(q_c_eq > zero(FT), λ_eq_fit, FT(-Inf)),
    )
    λ_eq = ifelse(iszero(curv), λ_eq_trunc, λ_eq_fit)
    return (; sigma_S, λ_lagrange, λ_eq)
end

"""
    _compute_sgs_moments(
        thp, ρ, T, q_tot, q_c, sgs_quad, T′T′, q′q′, corr_Tq, α,
        q_tot_cloud = q_tot, lin = 0, curv = 0, c = Inf32,
    )

The SGS moments `(sigma_S, λ_lagrange, λ_eq)` of the 1M condensate closures:

  - `sigma_S`: the linearized width of the centred saturation excess
    (`_sgs_linear_sigma_S`), clipped at `ϵ_numerics(FT)`.
  - `λ_lagrange`: the Lagrange multiplier of the actual condensate
    `max(0, λ + α S′)`, solving the continuous truncated-Gaussian constraint
    `E[max(0, λ + α S′)] = q_c` (`_continuous_lagrange`, with
    `σ_S_eff = α σ_S` floored so it stays finite where `q_c` and `α` both
    vanish).
  - `λ_eq`: the multiplier of the equilibrium condensate `max(0, λ_eq + S′)`,
    the mean of the Gaussian whose expectation is the equilibrium condensate
    `q_c_eq = equilibrium_condensate(μ_{S,cloud}, σ_S, lin, curv, c)` of the
    mean cloud excess `μ_{S,cloud} = q_tot_cloud − q_sat(T, ρ)`
    (`q_tot_cloud = q_tot − q_rai − q_sno`): the expectation under the
    displacement truncated at `c` standard deviations
    (`truncated_displacement_condensate`), or, with nonzero displacement
    coefficients `(lin, curv)` (`displacement_curvature_coefficients`), the
    curvature-aware `displacement_condensate(μ_{S,cloud}, σ_S, lin, curv)`.
    For the untruncated Gaussian (`c = Inf`, `curv = 0`), `λ_eq` is
    `μ_{S,cloud}` itself; where the truncated `q_c_eq` vanishes,
    `λ_eq = −Inf`, so that no node holds equilibrium condensate. The nodes
    keep the Gaussian `S′`, so with truncation or curvature only the mean
    equilibrium condensate is matched; its edge `−λ_eq` differs from the
    support of the truncated distribution.

The conditional-moment node rule integrates both piecewise-linear condensates
to CDF-approximation accuracy, so these continuous multipliers preserve the
condensate at its nodes.

Without SGS sampling (`nothing`, `GridMeanSGS`), all mass sits at the mean:
`sigma_S = ϵ_numerics(FT)`, `λ_lagrange = q_c`, and `λ_eq = max(0, μ_{S,cloud})`
directly, matching the σ_S → 0 limit.
"""
@inline function _compute_sgs_moments(
    thp, ρ, T, q_tot, q_c,
    sgs_quad, T′T′, q′q′, corr_Tq, α,
    q_tot_cloud = q_tot,
    lin = zero(ρ),
    curv = zero(ρ),
    c = Inf32,
)
    q_sat = TD.q_vap_saturation(thp, T, ρ)
    not_quadrature(sgs_quad) &&
        return _gridmean_sgs_moments(q_c, q_tot_cloud, q_sat)
    mu_S_cloud = q_tot_cloud - q_sat
    sigma_S = _sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr_Tq)
    q_c_eq = equilibrium_condensate(mu_S_cloud, sigma_S, lin, curv, c)
    return _sgs_moments_given_eq(q_c, mu_S_cloud, sigma_S, α, q_c_eq, curv, c)
end

@inline function _gridmean_sgs_moments(q_c, q_tot_cloud, q_sat)
    FT = typeof(q_sat)
    return (;
        sigma_S = ϵ_numerics(FT),
        λ_lagrange = q_c,
        λ_eq = max(zero(FT), q_tot_cloud - q_sat),
    )
end

"""
    cloud_env_state(Y, p, thermo_params, ::Val{materialize})

State of the domain that carries the SGS cloud closure — the environment under
`PrognosticEDMFX`, the grid mean otherwise — as
`(; ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip)` (see `_get_env_ρ_T_q`,
`_get_condensate_means`, and `_get_precip_mean`).

With `materialize = true`, the lazy fields are written to `ᶜtemp_scalar`,
`ᶜtemp_scalar_2`, `ᶜtemp_scalar_3`, and `ᶜtemp_scalar_7`; otherwise they stay
lazy. Without EDMF, the grid-mean mixing length overwrites `ᶜtemp_scalar` and
`ᶜtemp_scalar_2` in every covariance update, so a state that must outlive one
update stays lazy.
"""
function cloud_env_state(
    Y,
    p,
    thermo_params,
    ::Val{materialize},
) where {materialize}
    (; turbconv_model, microphysics_model) = p.atmos
    ᶜρ_env, ᶜT_mean, ᶜq_mean = _get_env_ρ_T_q(Y, p, thermo_params, turbconv_model)
    ᶜq_lcl, ᶜq_icl = _get_condensate_means(Y, p, turbconv_model, microphysics_model)
    ᶜq_precip = _get_precip_mean(Y, p, turbconv_model, microphysics_model)
    if materialize
        ᶜρ_env = _materialized(p.scratch.ᶜtemp_scalar, ᶜρ_env)
        ᶜq_lcl = _materialized(p.scratch.ᶜtemp_scalar_2, ᶜq_lcl)
        ᶜq_icl = _materialized(p.scratch.ᶜtemp_scalar_3, ᶜq_icl)
        ᶜq_precip = _materialized(p.scratch.ᶜtemp_scalar_7, ᶜq_precip)
    end
    return (; ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip)
end
_materialized(dest, src::Union{Fields.Field, Number}) = src
_materialized(dest, src) = (dest .= src)

"""
    set_quadrature_cloud_fraction!(Y, p, env_state, c0, ::Val{aitken})

Picard update of the `QuadratureCloud` cloud fraction in one column loop for
non-EDMF models (`PrognosticEDMFX` uses the fused sweep
`_set_covariance_cache_and_cloud_fraction_fused_edmf!`): the truncated-Gaussian
closure with the linearized `σ_S` (see `_compute_cloud_fraction`) at the state
`env_state` (`cloud_env_state`), centred on the cloud-available water (total
water less precipitation). Without `aitken`, the new iterate replaces the cloud
fraction; with it, the guarded Aitken acceleration of the initial iterate `c0`,
the current cloud fraction (the first Picard iterate), and the new iterate does,
so the new iterate is not stored until the current cloud fraction is read.
"""
function set_quadrature_cloud_fraction!(
    Y, p, env_state, c0, ::Val{aitken},
) where {aitken}
    (; ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip) = env_state
    (; ᶜcloud_fraction, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    zero_FT = zero(eltype(p.params))
    sgs_quad = p.atmos.sgs_quadrature
    σ_floor = cloud_fraction_floor(p.params)
    c = equilibrium_condensate_truncation(p)
    # The cloud-available water enters the loop as a lazy field: without
    # prognostic precipitation `ᶜq_precip` is a number, which the column loop
    # cannot slice on its own.
    ᶜq_cloud = @. lazy(max(zero_FT, ᶜq_mean - ᶜq_precip))
    DataLayouts.foreach_column(
        ᶜcloud_fraction, c0, ᶜT_mean, ᶜρ_env, ᶜq_cloud, ᶜq_lcl, ᶜq_icl,
        ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα,
    ) do ᶜcloud_fraction, c0, ᶜT_mean, ᶜρ_env, ᶜq_cloud, ᶜq_lcl, ᶜq_icl,
    ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα
        ᶜcf = @. _compute_cloud_fraction(
            thermo_params, ᶜT_mean, ᶜρ_env, ᶜq_cloud, ᶜq_lcl, ᶜq_icl,
            $(sgs_quad), ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, $(σ_floor), $(c),
        )
        if aitken
            @. ᶜcloud_fraction = _aitken_picard_helper(c0, ᶜcloud_fraction, ᶜcf)
        else
            @. ᶜcloud_fraction = ᶜcf
        end
    end
    return nothing
end

"""
    set_sgs_moments_and_cloud_fraction!(Y, p, env_state)

Final post-Aitken update for the 1M and 2M schemes, in one column loop: fill
`ᶜsgs_moments = (sigma_S, λ_lagrange, λ_eq)` (`_compute_sgs_moments`), then
compute `ᶜcloud_fraction` consistently with the augmented `σ_aug` closure (see
`_compute_cloud_fraction`) at the state `env_state` (`cloud_env_state`), with
EDMF updraft weighting (`_edmf_weight_cloud_fraction!`). Where it is allocated,
`ᶜcloud_fraction⁰` keeps the environment cloud fraction before the weighting.
"""
NVTX.@annotate function set_sgs_moments_and_cloud_fraction!(Y, p, env_state)
    (; ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip) = env_state
    (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜsgs_moments, ᶜcloud_fraction) =
        p.precomputed
    (; turbconv_model, microphysics_model) = p.atmos
    thermo_params = CAP.thermodynamics_params(p.params)
    zero_FT = zero(eltype(p.params))
    sgs_quad = p.atmos.sgs_quadrature
    σ_floor = cloud_fraction_floor(p.params)
    c = equilibrium_condensate_truncation(p)
    draft_state = draft_thermo_state_function(p)
    # The displacement coefficients enter the loop as a field only when the
    # curvature-aware condensate is configured; otherwise `_disp_lin` and
    # `_disp_curv` of a scalar field give zeros, for which
    # `displacement_condensate` is the truncated-Gaussian expectation.
    ᶜdisp_S_or_zero =
        hasproperty(p.precomputed, :ᶜdisp_S) ? p.precomputed.ᶜdisp_S : ᶜcorr_Tq
    # Without `ᶜcloud_fraction⁰`, the copy of the environment cloud fraction
    # writes `ᶜcloud_fraction` onto itself.
    ᶜcloud_fraction⁰ =
        hasproperty(p.precomputed, :ᶜcloud_fraction⁰) ?
        p.precomputed.ᶜcloud_fraction⁰ : ᶜcloud_fraction
    DataLayouts.foreach_column(
        ᶜsgs_moments, ᶜcloud_fraction, ᶜcloud_fraction⁰, Y.c, ᶜρ_env, ᶜT_mean,
        ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα,
        ᶜdisp_S_or_zero, _edmf_weighting_fields(Y, p),
    ) do ᶜsgs_moments, ᶜcloud_fraction, ᶜcloud_fraction⁰, Yc, ᶜρ_env, ᶜT_mean,
    ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜdisp_S,
    drafts
        _sgs_moments_and_cloud_fraction_point!(
            ᶜsgs_moments, ᶜcloud_fraction, ᶜρ_env, ᶜT_mean, ᶜq_mean,
            (@. lazy(max(zero_FT, ᶜq_mean - ᶜq_precip))),
            ᶜq_lcl, ᶜq_icl, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα,
            (@. lazy(_disp_lin(ᶜdisp_S))), (@. lazy(_disp_curv(ᶜdisp_S))),
            c, thermo_params, sgs_quad, σ_floor,
        )
        @. ᶜcloud_fraction⁰ = ᶜcloud_fraction
        _edmf_weight_cloud_fraction!(
            ᶜcloud_fraction, Yc, drafts, ᶜρ_env, turbconv_model, microphysics_model,
            thermo_params, σ_floor.σ_abs, draft_state,
        )
    end
    return nothing
end

"""
    set_sgs_moments!(Y, p)

Refresh `ᶜsgs_moments = (sigma_S, λ_lagrange, λ_eq)` from the current state
`Y` without touching `ᶜcloud_fraction` or `ᶜprecip_frac`. Called by
`set_covariance_cache_and_cloud_fraction!` for cloud models other than a moist
`QuadratureCloud`, which fills `ᶜsgs_moments` together with its cloud fraction.
No-op when `ᶜsgs_moments` is not allocated (dry / 0M).
"""
NVTX.@annotate function set_sgs_moments!(Y, p)
    hasproperty(p.precomputed, :ᶜsgs_moments) || return nothing

    thermo_params = CAP.thermodynamics_params(p.params)
    turbconv_model = p.atmos.turbconv_model
    microphysics_model = p.atmos.microphysics_model

    ᶜρ_env, ᶜT_mean, ᶜq_mean =
        _get_env_ρ_T_q(Y, p, thermo_params, turbconv_model)
    ᶜq_lcl, ᶜq_icl =
        _get_condensate_means(Y, p, turbconv_model, microphysics_model)
    ᶜq_precip =
        _get_precip_mean(Y, p, turbconv_model, microphysics_model)
    sgs_quad = p.atmos.sgs_quadrature
    (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜsgs_moments) = p.precomputed

    # Without the curvature-aware condensate, `_disp_lin` and `_disp_curv` of the
    # scalar field `ᶜcorr_Tq` are zeros.
    ᶜdisp_S = hasproperty(p.precomputed, :ᶜdisp_S) ? p.precomputed.ᶜdisp_S : ᶜcorr_Tq
    c = equilibrium_condensate_truncation(p)
    @. ᶜsgs_moments = _compute_sgs_moments(
        thermo_params,
        ᶜρ_env,
        ᶜT_mean,
        ᶜq_mean,
        ᶜq_lcl + ᶜq_icl,
        $(sgs_quad),
        ᶜT′T′,
        ᶜq′q′,
        ᶜcorr_Tq,
        ᶜα,
        max(0, ᶜq_mean - ᶜq_precip),
        _disp_lin(ᶜdisp_S),
        _disp_curv(ᶜdisp_S),
        c,
    )
    return nothing
end

"""
    _sgs_moments_and_cloud_fraction_point!(
        ᶜsgs_moments, ᶜcloud_fraction, ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_cloud,
        ᶜq_lcl, ᶜq_icl, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, lin, curv, c,
        thermo_params, sgs_quad, σ_floor,
    )

Part of the column loop of `set_sgs_moments_and_cloud_fraction!`: fill the SGS
moments (`_compute_sgs_moments`) and the cloud fraction
(`_compute_cloud_fraction`) of one column. `lin` and `curv` are the
displacement coefficients, read from `ᶜdisp_S` or zero, `c` the
displacement truncation (`sgs_displacement_truncation`), and `σ_floor` the
`CloudFractionFloor` of the cloud-fraction width.
"""
@inline function _sgs_moments_and_cloud_fraction_point!(
    ᶜsgs_moments, ᶜcloud_fraction, ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_cloud,
    ᶜq_lcl, ᶜq_icl, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, lin, curv, c,
    thermo_params, sgs_quad, σ_floor,
)
    @. ᶜsgs_moments = _compute_sgs_moments(
        thermo_params, ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl + ᶜq_icl,
        $(sgs_quad), ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜq_cloud, lin, curv, c,
    )
    # The cloud fraction from `q_c` and `σ_S` with the augmented-width closure,
    # centred on the cloud-available water and with the curvature-aware
    # coefficients where they are configured. `Φ(λ/σ_aug)` is not usable
    # because `λ` is solved with the equilibrium `σ_S_eff`, not `σ_aug`. This
    # overwrites the Picard iterate with a value consistent with the final SGS
    # moments, so the caller re-applies the EDMF weighting
    # (`_edmf_weight_cloud_fraction!`).
    @. ᶜcloud_fraction = _compute_cloud_fraction(
        ᶜq_lcl + ᶜq_icl,
        ᶜq_cloud - TD.q_vap_saturation(thermo_params, ᶜT_mean, ᶜρ_env),
        ᶜsgs_moments.sigma_S,
        ᶜα,
        $(σ_floor),
        lin,
        curv,
        c,
    )
    return nothing
end

"""
    _edmf_weight_cloud_fraction!(
        ᶜcloud_fraction, Yc, drafts, ᶜρ_env, turbconv_model, microphysics_model,
        thermo_params, σ_abs, draft_state,
    )

Column body of the EDMF cloud weighting in fused loops: scale the environment
cloud fraction by the environment area fraction and add the cloudy area of each
updraft, `draft_area(ρaʲ, ρʲ)` times its cover `_updraft_cloud_fraction`. The
cover is binary under equilibrium microphysics. Under non-equilibrium
microphysics it is the truncated-Gaussian cover against the updraft vapor
subsaturation deficit, floored by `σ_abs`, of the prognostic cloud condensate
`q_lclʲ + q_iclʲ` (the condensate of the draft state includes
precipitation). No-op without `PrognosticEDMFX`. The draft fields come from
`_edmf_weighting_fields`, and `draft_state` (`draft_thermo_state_function`)
evaluates the draft states from them.
"""
@inline _edmf_weight_cloud_fraction!(
    ᶜcloud_fraction, Yc, drafts, ᶜρ_env, turbconv_model, microphysics_model,
    thermo_params, σ_abs, draft_state,
) = nothing
@inline function _edmf_weight_cloud_fraction!(
    ᶜcloud_fraction, Yc, drafts, ᶜρ_env, turbconv_model::PrognosticEDMFX,
    microphysics_model, thermo_params, σ_abs, draft_state,
)
    ᶜρa⁰ = @. lazy(ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model))
    @. ᶜcloud_fraction *= draft_area(ᶜρa⁰, ᶜρ_env)
    for j in 1:n_mass_flux_subdomains(turbconv_model)
        ᶜsgsʲ = Yc.sgsʲs.:($j)
        ᶜρʲ = drafts.ᶜρʲs.:($j)
        ᶜstateʲ = @. lazy(draft_state(ᶜsgsʲ, drafts.ᶜΦ, drafts.ᶜp))
        @. ᶜcloud_fraction +=
            draft_area(ᶜsgsʲ.ρa, ᶜρʲ) * _updraft_state_cloud_fraction(
                thermo_params, ᶜstateʲ, ᶜρʲ, ᶜsgsʲ, σ_abs, microphysics_model,
            )
    end
    return nothing
end

"""
    _updraft_cloud_fraction(
        thermo_params, Tʲ, ρʲ, q_totʲ, q_liq_totʲ, q_ice_totʲ,
        q_lclʲ, q_iclʲ, σ_abs, microphysics_model,
    )

Cloud fraction within updraft `j` [-].

Under equilibrium microphysics, `1` where `TD.has_condensate` holds for
`q_lclʲ + q_iclʲ` and `0` otherwise. Under non-equilibrium microphysics, the
truncated-Gaussian cover `Φ(z)`, with `z` from `_compute_z` at the normalized
condensate

    C = q_cʲ / max(√(δ_subʲ² + σ_abs²), ϵ_numerics),

where `q_cʲ = max(0, q_lclʲ + q_iclʲ)` is the cloud condensate and
`δ_subʲ = max(0, q_sat(Tʲ, ρʲ, q_lclʲ, q_iclʲ) − q_vapʲ)` the vapor
subsaturation deficit, with `q_vapʲ = q_totʲ − q_liq_totʲ − q_ice_totʲ` (the
condensed water includes precipitation). The cover is `0` where
`TD.has_condensate` fails. Above the lifting condensation level (`δ_subʲ = 0`,
`q_cʲ ≫ σ_abs`) the updraft is fully cloudy; below it (`δ_subʲ ≫ q_cʲ`), trace
entrained or diffused condensate gives almost no cover.
"""
@inline function _updraft_cloud_fraction(
    thermo_params,
    Tʲ,
    ρʲ,
    q_totʲ,
    q_liq_totʲ,
    q_ice_totʲ,
    q_lclʲ,
    q_iclʲ,
    σ_abs,
    ::NonEquilibriumMicrophysics,
)
    FT = typeof(Tʲ)
    q_cʲ = max(zero(FT), q_lclʲ + q_iclʲ)
    q_vapʲ = max(
        zero(FT),
        q_totʲ - max(zero(FT), q_liq_totʲ) - max(zero(FT), q_ice_totʲ),
    )
    q_satʲ = TD.q_vap_saturation(
        thermo_params,
        Tʲ,
        ρʲ,
        max(zero(FT), q_lclʲ),
        max(zero(FT), q_iclʲ),
    )
    δ_subʲ = max(zero(FT), q_satʲ - q_vapʲ)
    σ_upʲ = max(sqrt(δ_subʲ^2 + FT(σ_abs)^2), ϵ_numerics(FT))
    # Both arms evaluate, so the kernel has no branch on the condensate test.
    return ifelse(
        TD.has_condensate(thermo_params, q_cʲ),
        normal_cdf(_compute_z(q_cʲ / σ_upʲ)),
        zero(FT),
    )
end
@inline function _updraft_cloud_fraction(
    thermo_params,
    Tʲ,
    ρʲ,
    q_totʲ,
    q_liq_totʲ,
    q_ice_totʲ,
    q_lclʲ,
    q_iclʲ,
    σ_abs,
    microphysics_model,
)
    FT = typeof(Tʲ)
    return ifelse(
        TD.has_condensate(thermo_params, max(zero(FT), q_lclʲ + q_iclʲ)),
        one(FT),
        zero(FT),
    )
end

# The draft densities, the geopotential, and the grid-mean pressure that the EDMF
# cloud weighting reads in fused loops, which evaluate the draft states from them
# (`draft_thermo_state_function`).
function _edmf_weighting_fields(Y, p)
    p.atmos.turbconv_model isa PrognosticEDMFX || return (;)
    return (; p.precomputed.ᶜρʲs, p.core.ᶜΦ, p.precomputed.ᶜp)
end

"""
    _updraft_state_cloud_fraction(
        thermo_params, stateʲ, ρʲ, sgsʲ, σ_abs, microphysics_model,
    )

`_updraft_cloud_fraction` of an updraft at one point, from its thermodynamic state
`stateʲ` (`draft_thermo_state`), density `ρʲ`, and prognostic variables `sgsʲ`. The
cloud condensate is the prognostic `q_lclʲ` and `q_iclʲ` with non-equilibrium
microphysics, and the condensate of `stateʲ` otherwise. Each point evaluates the
state once.
"""
@inline function _updraft_state_cloud_fraction(
    thermo_params, stateʲ, ρʲ, sgsʲ, σ_abs, microphysics_model,
)
    (q_lclʲ, q_iclʲ) = _updraft_point_condensate(sgsʲ, stateʲ, microphysics_model)
    return _updraft_cloud_fraction(
        thermo_params, stateʲ.T, ρʲ, stateʲ.q_tot_nonneg, stateʲ.q_liq,
        stateʲ.q_ice, q_lclʲ, q_iclʲ, σ_abs,
        microphysics_model,
    )
end
@inline _updraft_point_condensate(sgsʲ, _, ::NonEquilibriumMicrophysics) =
    (sgsʲ.q_lcl, sgsʲ.q_icl)
@inline _updraft_point_condensate(_, stateʲ, _) =
    (stateʲ.q_liq, stateʲ.q_ice)

"""
    set_precip_fraction!(Y, p)

Fill `p.precomputed.ᶜprecip_frac` with the precipitation fraction `a_p`, the
area fraction of the cell that precipitation falls through, by maximum-random
overlap of the cloud cover swept from the model top down:

    a_p(k) = max(CF(k), f_decay · a_p(k+1))   where q_rai + q_sno > q_min
    a_p(k) = 0                                 otherwise

with `f_decay = sgs_precip_overlap_decay` (`1` is pure maximum overlap; the
shrink is applied per level). A precipitation-free level resets the recursion,
so a shaft that evaporates completely does not seed the layers below it.

The recursion is seeded with `ᶜcloud_fraction`, the single-domain cover of the
cell; the precipitation mask uses the precipitation of the
domain the quadrature integrates (the environment under `PrognosticEDMFX`).
`a_p` enters the node rule only as the fraction of the PDF that carries the
shaft (`sgs_precip_shaft_threshold`); the per-node assignment is normalized
by the weight of the shaft nodes, so no measure consistency between the cover
and the node rule is required for conservation.

Mutates `p.precomputed.ᶜprecip_frac`.
"""
NVTX.@annotate function set_precip_fraction!(
    Y,
    p,
    ᶜq_precip = _get_precip_mean(
        Y,
        p,
        p.atmos.turbconv_model,
        p.atmos.microphysics_model,
    ),
)
    hasproperty(p.precomputed, :ᶜprecip_frac) || return nothing
    FT = eltype(p.params)
    f_decay = clamp(FT(CAP.sgs_precip_overlap_decay(p.params)), zero(FT), one(FT))
    thermo_params = CAP.thermodynamics_params(p.params)
    _precip_fraction_sweep!(
        p.precomputed.ᶜprecip_frac,
        p.precomputed.ᶜcloud_fraction,
        ᶜq_precip,
        f_decay,
        FT(TD.Parameters.q_min(thermo_params)),
    )
    return nothing
end

"""
    _precip_fraction_sweep!(ᶜprecip_frac, ᶜcf, ᶜq_precip, f_decay, q_precip_min)

Run the maximum-random overlap recursion of `set_precip_fraction!` on plain
fields, writing `a_p` into `ᶜprecip_frac`. Levels with
`ᶜq_precip ≤ q_precip_min` carry no shaft; the cover is taken non-negative.

On GPUs the recursion is one `Operators.column_accumulate!` from the top level
down, seeded with `-1`, which marks the top level: it takes the cover there
without the `min(1, ·)` bound of the levels below it, as the level loop does. On
CPUs it is a loop of level broadcasts, since the CPU path of
`column_accumulate!` materializes a level `Field` per level per column; the loop
allocates per level independent of the number of columns. The two give the same
result to the bit.
"""
function _precip_fraction_sweep!(ᶜprecip_frac, ᶜcf, ᶜq_precip, f_decay, q_precip_min)
    FT = eltype(ᶜprecip_frac)
    (zero_FT, one_FT) = (zero(FT), one(FT))
    if ClimaComms.device(ᶜprecip_frac) isa ClimaComms.CUDADevice
        input = Base.broadcasted(tuple, ᶜcf, ᶜq_precip)
        Operators.column_accumulate!(
            ᶜprecip_frac, input; init = -one_FT, reverse = true,
        ) do a_p_above, (cf, q_precip)
            ifelse(
                q_precip > q_precip_min,
                ifelse(
                    a_p_above < zero_FT,
                    max(cf, zero_FT),
                    min(one_FT, max(max(cf, zero_FT), f_decay * a_p_above)),
                ),
                zero_FT,
            )
        end
        return nothing
    end
    # A negative value is the sentinel for a precipitation-free level, so the
    # seed takes the cover clamped non-negative.
    @. ᶜprecip_frac =
        ifelse(ᶜq_precip > q_precip_min, max(ᶜcf, zero_FT), -one_FT)
    # Level 1 is the bottom model level, so the recursion runs from the last
    # level down. The top level has no shaft above it, so its sentinel just
    # resolves to zero.
    nz = Spaces.nlevels(axes(ᶜprecip_frac))
    ᶜa_p_above = Fields.level(ᶜprecip_frac, nz)
    @. ᶜa_p_above = max(ᶜa_p_above, zero_FT)
    for level in (nz - 1):-1:1
        ᶜa_p = Fields.level(ᶜprecip_frac, level)
        @. ᶜa_p = ifelse(
            ᶜa_p < zero_FT,
            zero_FT,
            min(one_FT, max(ᶜa_p, f_decay * ᶜa_p_above)),
        )
        ᶜa_p_above = ᶜa_p
    end
    return nothing
end

# ============================================================================
# Cloud Fraction Dispatch Methods
# ============================================================================

"""
    set_cloud_fraction!(Y, p, microphysics_model, cloud_model, c0 = nothing)

Compute the grid-scale cloud fraction from subgrid-scale properties and store it in
`p.precomputed.ᶜcloud_fraction`. Given the initial Picard iterate `c0` of
`set_covariance_cache_and_cloud_fraction!`, store the guarded Aitken acceleration
(`_aitken_picard_helper`) of `c0`, the current cloud fraction, and the new value
instead. Only the `MLCloud` value depends on the covariances; the others have equal
Picard iterates, which are their own acceleration, so they ignore `c0`.

Dispatches on `microphysics_model` and `cloud_model`:

  - `DryModel`: cloud fraction is zero everywhere.
  - `GridScaleCloud`: 1 where grid-scale condensate is present, 0 otherwise.
    Under `PrognosticEDMFX`, the environment cloud fraction is the same cover of
    the environment cloud condensate.
  - `MLCloud`: the neural-network prediction (see `set_ml_cloud_fraction!`).

A moist `QuadratureCloud` is updated in fused column loops instead
(`set_quadrature_cloud_fraction!`).

Mutates `p.precomputed.ᶜcloud_fraction` (and, for `GridScaleCloud` and
`MLCloud`, `ᶜcloud_fraction⁰` when allocated); the return value is unused.
"""
NVTX.@annotate function set_cloud_fraction!(Y, p, ::DryModel, cloud_model, c0 = nothing)
    FT = eltype(p.params)
    p.precomputed.ᶜcloud_fraction .= FT(0)
end
NVTX.@annotate function set_cloud_fraction!(
    Y,
    p,
    microphysics_model::MoistMicrophysics,
    ::GridScaleCloud,
    c0 = nothing,
)
    ᶜq_lcl, ᶜq_icl = _grid_mean_cloud_condensate(Y, p, microphysics_model)
    thermo_params = CAP.thermodynamics_params(p.params)
    FT = eltype(p.params)
    @. p.precomputed.ᶜcloud_fraction =
        ifelse(
            TD.has_condensate(thermo_params, ᶜq_lcl + ᶜq_icl),
            FT(1),
            FT(0),
        )
    # Under `PrognosticEDMFX`, the environment cloud fraction is the same binary
    # cover of the environment cloud condensate.
    if hasproperty(p.precomputed, :ᶜcloud_fraction⁰)
        ᶜq_lcl⁰, ᶜq_icl⁰ = _get_condensate_means(
            Y, p, p.atmos.turbconv_model, microphysics_model,
        )
        @. p.precomputed.ᶜcloud_fraction⁰ = ifelse(
            TD.has_condensate(thermo_params, ᶜq_lcl⁰ + ᶜq_icl⁰),
            FT(1),
            FT(0),
        )
    end
end

"""
    _grid_mean_cloud_condensate(Y, p, microphysics_model)

Grid-mean cloud condensate `(ᶜq_lcl, ᶜq_icl)`, used by `GridScaleCloud` and,
without EDMF, by `_get_condensate_means`. With non-equilibrium
microphysics, uses the prognostic cloud condensate only; the precomputed
`ᶜq_liq` / `ᶜq_ice` include precipitation (`q_rai` / `q_sno`), which should
not count as cloud.
"""
_grid_mean_cloud_condensate(Y, p, ::NonEquilibriumMicrophysics) = (
    (@. lazy(max(0, specific(Y.c.ρq_lcl, Y.c.ρ)))),
    (@. lazy(max(0, specific(Y.c.ρq_icl, Y.c.ρ)))),
)
_grid_mean_cloud_condensate(Y, p, microphysics_model) =
    (p.precomputed.ᶜq_liq, p.precomputed.ᶜq_ice)

"""
    _grid_mean_precipitation(Y, p, microphysics_model)

Grid-mean non-negative precipitation `q_rai + q_sno`: a lazy field for
non-equilibrium microphysics, which carries `ρq_rai` and `ρq_sno`, and zero
for models without prognostic precipitation (dry, 0M).
"""
_grid_mean_precipitation(Y, p, ::NonEquilibriumMicrophysics) = @. lazy(
    max(0, specific(Y.c.ρq_rai, Y.c.ρ)) + max(0, specific(Y.c.ρq_sno, Y.c.ρ)),
)
_grid_mean_precipitation(Y, p, microphysics_model) = zero(eltype(p.params))
NVTX.@annotate function set_cloud_fraction!(
    Y,
    p,
    ::MoistMicrophysics,
    qc::MLCloud,
    c0 = nothing,
)
    thermo_params = CAP.thermodynamics_params(p.params)
    turbconv_model = p.atmos.turbconv_model
    microphysics_model = p.atmos.microphysics_model

    # Get environment state, condensate, and covariances
    ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜθ_mean, _, _, _, _ =
        _compute_cloud_state(Y, p, thermo_params, turbconv_model, microphysics_model)

    set_ml_cloud_fraction!(
        Y,
        p,
        qc,
        thermo_params,
        turbconv_model,
        ᶜρ_env,
        ᶜT_mean,
        ᶜq_mean,
        ᶜθ_mean,
        c0,
    )
end

# ============================================================================
# Internal Helper Functions
# ============================================================================

"""
    _env_air_density(Y, p, thermo_params)

Lazy environment air density `ᶜρ⁰` [kg/m³] for `PrognosticEDMFX`.
"""
function _env_air_density(Y, p, thermo_params)
    (; ᶜp) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    eps_FT = eps(eltype(thermo_params))
    return @. lazy(
        max(
            eps_FT,
            TD.air_density(
                thermo_params,
                ᶜT⁰,
                ᶜp,
                ᶜq_tot_nonneg⁰,
                ᶜq_liq⁰,
                ᶜq_ice⁰,
            ),
        ),
    )
end

"""
    _env_area_fraction(Y, p, thermo_params, turbconv_model)

Environment area fraction `ᶜa⁰` [-] for `PrognosticEDMFX`, or `1` otherwise.
"""
function _env_area_fraction(Y, p, thermo_params, turbconv_model::PrognosticEDMFX)
    ᶜρa⁰ = @. lazy(ρa⁰(Y.c.ρ, Y.c.sgsʲs, turbconv_model))
    ᶜρ⁰ = _env_air_density(Y, p, thermo_params)
    return @. lazy(draft_area(ᶜρa⁰, ᶜρ⁰))
end
_env_area_fraction(Y, p, thermo_params, turbconv_model) = one(eltype(p.params))

"""
    _get_env_ρ_T_q(Y, p, thermo_params, turbconv_model)

Return the density, temperature and total specific humidity `(ᶜρ, ᶜT, ᶜq_tot)`
of the subdomain that holds the SGS closure: the environment (`ᶜT⁰`,
`ᶜq_tot_nonneg⁰`, `_env_air_density`) under `PrognosticEDMFX`, the grid mean
otherwise. The SGS quadrature, its moisture-variance bound and the θ→T
Jacobian are all evaluated at this state (`cloud_env_state`).
`_compute_cloud_state` adds the condensate means and variances.
"""
function _get_env_ρ_T_q(Y, p, thermo_params, turbconv_model)
    (; ᶜT, ᶜq_tot_nonneg) = p.precomputed
    if turbconv_model isa PrognosticEDMFX
        (; ᶜT⁰, ᶜq_tot_nonneg⁰) = ᶜenv_thermo_fields(Y, p)
        ᶜρ_env = _env_air_density(Y, p, thermo_params)
        return ᶜρ_env, ᶜT⁰, ᶜq_tot_nonneg⁰
    else
        return Y.c.ρ, ᶜT, ᶜq_tot_nonneg
    end
end

"""
    _compute_cloud_state(Y, p, thermo_params, turbconv_model, microphysics_model)

Compute environment state, condensate means, and variances for cloud fraction.

For PrognosticEDMFX, uses environment (⁰) fields; otherwise uses grid-scale fields.

# Returns

Tuple: `(ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜθ_mean, ᶜq_lcl, ᶜq_icl, ᶜT′T′, ᶜq′q′)`
"""
function _compute_cloud_state(Y, p, thermo_params, turbconv_model, microphysics_model)
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed

    if turbconv_model isa PrognosticEDMFX
        (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
        ᶜρ_env = _env_air_density(Y, p, thermo_params)
        ᶜT_mean = ᶜT⁰
        ᶜq_mean = ᶜq_tot_nonneg⁰
        ᶜθ_mean = @. lazy(
            TD.liquid_ice_pottemp(
                thermo_params,
                ᶜT⁰,
                ᶜρ_env,
                ᶜq_tot_nonneg⁰,
                ᶜq_liq⁰,
                ᶜq_ice⁰,
            ),
        )
    else
        ᶜρ_env = Y.c.ρ
        ᶜT_mean = ᶜT
        ᶜq_mean = ᶜq_tot_nonneg
        ᶜθ_mean = @. lazy(
            TD.liquid_ice_pottemp(
                thermo_params,
                ᶜT,
                Y.c.ρ,
                ᶜq_tot_nonneg,
                ᶜq_liq,
                ᶜq_ice,
            ),
        )
    end

    # Get condensate means
    ᶜq_lcl, ᶜq_icl = _get_condensate_means(Y, p, turbconv_model, microphysics_model)

    # Get T-based variances from cache
    (; ᶜT′T′, ᶜq′q′) = p.precomputed

    return ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜθ_mean, ᶜq_lcl, ᶜq_icl, ᶜT′T′, ᶜq′q′
end

"""
    _get_condensate_means(Y, p, turbconv_model, microphysics_model)

Mean cloud condensate `(ᶜq_lcl, ᶜq_icl)` of the domain that carries the SGS
cloud closure: the environment for PrognosticEDMFX
(`_env_cloud_condensate`), the grid mean otherwise
(`_grid_mean_cloud_condensate`). Updraft contributions are added
separately by `_edmf_weight_cloud_fraction!`.
"""
_get_condensate_means(Y, p, turbconv_model, microphysics_model) =
    turbconv_model isa PrognosticEDMFX ?
    _env_cloud_condensate(Y, p, microphysics_model) :
    _grid_mean_cloud_condensate(Y, p, microphysics_model)

"""
    _env_cloud_condensate(Y, p, microphysics_model)

Environment cloud condensate `(ᶜq_lcl⁰, ᶜq_icl⁰)` for PrognosticEDMFX. With
non-equilibrium microphysics, uses the environment cloud condensate only; the
environment `ᶜq_liq⁰` / `ᶜq_ice⁰` include precipitation (`q_rai⁰` / `q_sno⁰`),
which should not count as cloud.
"""
_env_cloud_condensate(Y, p, ::NonEquilibriumMicrophysics) = (
    (@. lazy(max(0, $(ᶜspecific_env_value(@name(q_lcl), Y, p))))),
    (@. lazy(max(0, $(ᶜspecific_env_value(@name(q_icl), Y, p))))),
)
function _env_cloud_condensate(Y, p, microphysics_model)
    (; ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    return (ᶜq_liq⁰, ᶜq_ice⁰)
end

"""
    _get_precip_mean(Y, p, turbconv_model, microphysics_model)

Non-negative mean precipitation `q_rai + q_sno` of the domain that carries the
SGS cloud closure: the environment for PrognosticEDMFX
(`_env_precipitation`), the grid mean otherwise (`_grid_mean_precipitation`).
Each species is clamped non-negative as in `_sgs_cell_step_1m`, so the
cloud-available excess `μ_{S,cloud}` of `_compute_sgs_moments` and the node
excess `S_raw_cloud` of the cell step subtract the same precipitation.
"""
_get_precip_mean(Y, p, turbconv_model, microphysics_model) =
    turbconv_model isa PrognosticEDMFX ?
    _env_precipitation(Y, p, microphysics_model) :
    _grid_mean_precipitation(Y, p, microphysics_model)

"""
    _env_precipitation(Y, p, microphysics_model)

Environment non-negative precipitation `q_rai⁰ + q_sno⁰` for PrognosticEDMFX:
a lazy field for non-equilibrium microphysics, which carries `q_rai` and
`q_sno`, and zero for models without prognostic precipitation (dry, 0M).
"""
_env_precipitation(Y, p, ::NonEquilibriumMicrophysics) = @. lazy(
    max(0, $(ᶜspecific_env_value(@name(q_rai), Y, p))) +
    max(0, $(ᶜspecific_env_value(@name(q_sno), Y, p))),
)
_env_precipitation(Y, p, microphysics_model) = zero(eltype(p.params))

"""
    _updraft_cloud_condensate(Y, p, j, microphysics_model)

Cloud condensate of updraft `j`, used by `_updraft_cloud_fraction`.
With non-equilibrium microphysics, uses the prognostic cloud condensate
(`q_lclʲ`, `q_iclʲ`) only; the draft `ᶜq_liqʲs` / `ᶜq_iceʲs` include
precipitation (`q_raiʲ` / `q_snoʲ`), which should not count as cloud.
"""
_updraft_cloud_condensate(Y, p, j, microphysics_model) =
    updraft_cloud_condensate(
        Y.c.sgsʲs.:($j), ᶜdraft_thermo_state(Y, p, j), microphysics_model,
    )

"""
    updraft_cloud_condensate(ᶜsgsʲ, ᶜstateʲ, microphysics_model)

`_updraft_cloud_condensate` of an updraft with prognostic variables `ᶜsgsʲ` and
lazy thermodynamic state `ᶜstateʲ` (`draft_thermo_state`), which are fields or
their columns inside column loops.
"""
@inline updraft_cloud_condensate(ᶜsgsʲ, _, ::NonEquilibriumMicrophysics) =
    (ᶜsgsʲ.q_lcl, ᶜsgsʲ.q_icl)
@inline updraft_cloud_condensate(_, ᶜstateʲ, _) = (
    (@. lazy(thermo_q_liq(ᶜstateʲ))),
    (@. lazy(thermo_q_ice(ᶜstateʲ))),
)

"""
    _updraft_cloud_condensate_and_area!(
        ᶜcf_upʲ, Y, p, j, thermo_params, microphysics_model,
    )

Mean in-cloud condensate `ᶜμʲ` [kg/kg] and cloudy area fraction `ᶜaʲ` [-] of
updraft `j`, as lazy fields on its cover `cf_upʲ` (`_updraft_cloud_fraction`),
which is written to `ᶜcf_upʲ`: `ᶜaʲ = draft_area(ρaʲ, ρʲ) · cf_upʲ` and
`ᶜμʲ = q_draftʲ / cf_upʲ` (`0` where clear), so that `ᶜaʲ · ᶜμʲ` is the
updraft's total cloud condensate `draft_area · q_draftʲ`. The cover is
materialized because the broadcasts that read `ᶜμʲ` and `ᶜaʲ` repeat it, and
each repetition of its eight updraft fields adds to the parameter block of
the GPU kernel, which is limited to 4 KiB on pre-Volta devices.
"""
function _updraft_cloud_condensate_and_area!(
    ᶜcf_upʲ, Y, p, j, thermo_params, microphysics_model,
)
    FT = eltype(p.params)
    (; ᶜρʲs) = p.precomputed
    ᶜstateʲ = ᶜdraft_thermo_state(Y, p, j)
    σ_abs = CAP.cloud_fraction_sigma_abs(p.params)
    ᶜq_liqʲ, ᶜq_iceʲ = _updraft_cloud_condensate(Y, p, j, microphysics_model)
    ᶜq_draftʲ = @. lazy(max(zero(FT), ᶜq_liqʲ) + max(zero(FT), ᶜq_iceʲ))
    @. ᶜcf_upʲ = _updraft_state_cloud_fraction(
        thermo_params,
        ᶜstateʲ,
        ᶜρʲs.:($$j),
        Y.c.sgsʲs.:($$j),
        σ_abs,
        microphysics_model,
    )
    ᶜaʲ = @. lazy(draft_area(Y.c.sgsʲs.:($$j).ρa, ᶜρʲs.:($$j)) * ᶜcf_upʲ)
    # The divisor is floored before the `ifelse`, whose arms both evaluate.
    ᶜμʲ = @. lazy(
        ifelse(
            ᶜcf_upʲ > zero(FT),
            ᶜq_draftʲ / max(ᶜcf_upʲ, floatmin(FT)),
            zero(FT),
        ),
    )
    return ᶜμʲ, ᶜaʲ
end

# ============================================================================
# Machine Learning Cloud Fraction
# ============================================================================

"""
    set_ml_cloud_fraction!(Y, p, ml_cloud, thermo_params, turbconv_model,
                          ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜθ_mean, c0 = nothing)

Overwrite `p.precomputed.ᶜcloud_fraction` with the ML prediction, or, given the
initial Picard iterate `c0`, with the guarded Aitken acceleration
(`_aitken_picard_helper`) of `c0`, the current cloud fraction, and the prediction.

The network is evaluated point-wise on non-dimensional π groups built from the
environment thermodynamic state, the mixing length, and the vertical gradients of
`q_tot` and `θ_liq_ice` (see `compute_ml_cloud_fraction`). Under
`PrognosticEDMFX`, the network sets the environment cloud fraction
(`ᶜcloud_fraction⁰` when allocated) and `_edmf_weight_cloud_fraction!` combines
it with the updraft cloudy area fractions to form `ᶜcloud_fraction`.

# Arguments

  - `Y`: State vector.
  - `p`: Cache; reads the face gradients `p.precomputed.ᶠ∂qt∂z` and `ᶠ∂θli∂z`, and
    uses `p.scratch.ᶜtemp_scalar_2` and `ᶜtemp_scalar_3` for their centered
    gradients (`ᶜVanLeer_gradient`).
  - `ml_cloud`: `MLCloud` configuration holding the trained network.
  - `thermo_params`: Thermodynamics parameters.
  - `turbconv_model`: Turbulence-convection model.
  - `ᶜρ_env`: Environment air density [kg/m³].
  - `ᶜT_mean`: Mean temperature [K].
  - `ᶜq_mean`: Mean total specific humidity [kg/kg].
  - `ᶜθ_mean`: Mean liquid-ice potential temperature [K].
  - `c0`: Initial Picard iterate of the cloud fraction, or `nothing`.

Mutates `p.precomputed.ᶜcloud_fraction` (and `ᶜcloud_fraction⁰` when allocated);
the return value is unused.
"""
function set_ml_cloud_fraction!(
    Y,
    p,
    ml_cloud::MLCloud,
    thermo_params,
    turbconv_model,
    ᶜρ_env,
    ᶜT_mean,
    ᶜq_mean,
    ᶜθ_mean,
    c0 = nothing,
)
    ᶜmixing_length_field = materialized_mixing_length!(Y, p)

    # Vertical gradients of q_tot and θ_liq_ice
    ᶜ∇q = p.scratch.ᶜtemp_scalar_2
    ᶜ∇q .= ᶜVanLeer_gradient(p.precomputed.ᶠ∂qt∂z)
    ᶜ∇θ = p.scratch.ᶜtemp_scalar_3
    ᶜ∇θ .= ᶜVanLeer_gradient(p.precomputed.ᶠ∂θli∂z)

    (; microphysics_model) = p.atmos
    σ_abs = CAP.cloud_fraction_sigma_abs(p.params)
    draft_state = draft_thermo_state_function(p)
    nn_model = ml_cloud.model
    @inline eval_ml_cf(l_mix, ∇q, ∇θ, ρ, T, q, θ) = compute_ml_cloud_fraction(
        nn_model,
        l_mix,
        ∇q,
        ∇θ,
        ρ,
        T,
        q,
        θ,
        thermo_params,
    )
    ᶜcloud_fraction = p.precomputed.ᶜcloud_fraction
    # Without `ᶜcloud_fraction⁰`, its slot holds `ᶜcloud_fraction`, which the
    # copy of the environment cloud fraction skips: the Aitken step still reads
    # the current iterate from it.
    has_cf⁰ = hasproperty(p.precomputed, :ᶜcloud_fraction⁰)
    ᶜcloud_fraction⁰ =
        has_cf⁰ ? p.precomputed.ᶜcloud_fraction⁰ : ᶜcloud_fraction
    has_c0 = !isnothing(c0)
    c0_or_cf = has_c0 ? c0 : ᶜcloud_fraction

    DataLayouts.foreach_column(
        ᶜcloud_fraction,
        c0_or_cf,
        ᶜcloud_fraction⁰,
        Y.c,
        ᶜmixing_length_field,
        ᶜ∇q,
        ᶜ∇θ,
        ᶜρ_env,
        ᶜT_mean,
        ᶜq_mean,
        ᶜθ_mean,
        _edmf_weighting_fields(Y, p),
    ) do ᶜcloud_fraction, c0_col, ᶜcloud_fraction⁰, Yc, ᶜl_mix, ᶜ∇q, ᶜ∇θ,
    ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜθ_mean, drafts
        ᶜcf = @. eval_ml_cf(
            ᶜl_mix,
            ᶜ∇q,
            ᶜ∇θ,
            ᶜρ_env,
            ᶜT_mean,
            ᶜq_mean,
            ᶜθ_mean,
        )
        if has_cf⁰
            @. ᶜcloud_fraction⁰ = ᶜcf
        end
        _edmf_weight_cloud_fraction!(
            ᶜcf,
            Yc,
            drafts,
            ᶜρ_env,
            turbconv_model,
            microphysics_model,
            thermo_params,
            σ_abs,
            draft_state,
        )
        if has_c0
            @. ᶜcloud_fraction =
                _aitken_picard_helper(c0_col, ᶜcloud_fraction, ᶜcf)
        else
            @. ᶜcloud_fraction = ᶜcf
        end
    end
end

"""
    compute_ml_cloud_fraction(nn_model, mixing_length, ∇q, ∇θ, ρ, T, q_tot, θli, thermo_params)

Compute ML-predicted cloud fraction at a single grid point using non-dimensional π groups.

The ML model was trained on four non-dimensional features:

  - π₁: Saturation deficit `(q_sat - q_tot) / q_sat`
  - π₂: Normalized distance to saturation `Δθ / θ_sat`
  - π₃: Moisture gradient term `((dq_sat/dθ × ∇θ - ∇q) × L) / q_sat`
  - π₄: Temperature gradient term `(∇θ × L) / θ_sat`

# Arguments

  - `nn_model`: Trained neural network model
  - `mixing_length`: Turbulent mixing length [m]
  - `∇q`: Vertical gradient of total specific humidity [kg/kg/m]
  - `∇θ`: Vertical gradient of liquid-ice potential temperature [K/m]
  - `ρ`: Air density [kg/m³]
  - `T`: Temperature [K]
  - `q_tot`: Total specific humidity [kg/kg]
  - `θli`: Liquid-ice potential temperature [K]
  - `thermo_params`: Thermodynamics parameters

# Returns

  - Cloud fraction ∈ [0, 1]
"""
function compute_ml_cloud_fraction(
    nn_model,
    mixing_length,
    ∇q,
    ∇θ,
    ρ,
    T,
    q_tot,
    θli,
    thermo_params,
)
    FT = eltype(thermo_params)

    # Finite difference step size [K] for computing ∂q_sat/∂θ
    Δθ_fd_step = FT(0.1)

    # Compute saturation using functional API
    q_sat = TD.q_vap_saturation(thermo_params, T, ρ)

    # Distance to saturation in θ-space (needed for π groups)
    Δθli, θli_sat, dqsatdθli =
        saturation_distance(q_tot, q_sat, T, ρ, θli, thermo_params, Δθ_fd_step)

    # Form non-dimensional π groups
    π_1 = (q_sat - q_tot) / q_sat
    π_2 = Δθli / θli_sat
    π_3 = ((dqsatdθli * ∇θ - ∇q) * mixing_length) / q_sat
    π_4 = (∇θ * mixing_length) / θli_sat

    return apply_cf_nn(nn_model, π_1, π_2, π_3, π_4)
end

"""
    saturation_distance(q_tot, q_sat, T, ρ, θli, thermo_params, Δθ_fd)

Compute the distance to saturation in θ-space using finite differences.

This function estimates how far the current state is from saturation
by computing a Newton step in θ_liq_ice space. Used for ML feature engineering.

# Arguments

  - `q_tot`: Total specific humidity [kg/kg]
  - `q_sat`: Saturation specific humidity [kg/kg]
  - `T`: Temperature [K]
  - `ρ`: Air density [kg/m³]
  - `θli`: Liquid-ice potential temperature [K]
  - `thermo_params`: Thermodynamics parameters
  - `Δθ_fd`: Finite difference step size for computing ∂q_sat/∂θ [K]

# Returns

  - `Δθli`: Distance to saturation in θ-space [K]
  - `θli_sat`: θ value at saturation [K]
  - `dq_sat_dθli`: Sensitivity of saturation humidity to θ [kg/kg/K]
"""
function saturation_distance(q_tot, q_sat, T, ρ, θli, thermo_params, Δθ_fd)
    FT = typeof(T)

    # Estimate perturbed temperature from perturbed θ
    # Using chain rule: ΔT ≈ (∂T/∂θ) × Δθ ≈ (T/θ) × Δθ (Exner factor approximation)
    ∂T_∂θ = T / max(θli, eps(FT))
    T_perturbed = T + ∂T_∂θ * Δθ_fd

    # Compute perturbed saturation using functional API
    q_sat_perturbed = TD.q_vap_saturation(thermo_params, T_perturbed, ρ)

    # Finite-difference derivative ∂q_sat / ∂θli
    dq_sat_dθli = (q_sat_perturbed - q_sat) / Δθ_fd

    # Newton step to saturation distance in θli-space
    # Avoids division by zero when derivative is very small
    Δθli = ifelse(
        abs(dq_sat_dθli) > eps(FT),
        (q_sat - q_tot) / dq_sat_dθli,
        FT(0),
    )
    θli_sat = θli + Δθli

    return Δθli, θli_sat, dq_sat_dθli
end

"""
    apply_cf_nn(model, π_1, π_2, π_3, π_4) -> FT

Apply the neural network model to compute cloud fraction from π groups.

# Arguments

  - `model`: Trained neural network (callable with SVector input)
  - `π_1`: Saturation deficit `(q_sat - q_tot) / q_sat`
  - `π_2`: Normalized distance to saturation `Δθ / θ_sat`
  - `π_3`: Moisture gradient term `((dq_sat/dθ × ∇θ - ∇q) × L) / q_sat`
  - `π_4`: Temperature gradient term `(∇θ × L) / θ_sat`

# Returns

Cloud fraction clamped to [0, 1].
"""
function apply_cf_nn(model, π_1::FT, π_2::FT, π_3::FT, π_4::FT) where {FT}
    return clamp((model(SA.SVector(π_1, π_2, π_3, π_4))[]), FT(0.0), FT(1.0))
end

# End-of-step read-only diagnostic evaluators for Wave 3 (`pilts`, `ginv`,
# `wup`, `fh`, `wst`, `s1fac`). All compute even when `c_h == c_neq == 0` so
# controls are populated, and never touch `p.scratch.temp_field_level_4`.
function _compute_sgs_pilts_diag!(out, Y, p)
    thermo_params = CAP.thermodynamics_params(p.params)
    is_edmf = p.atmos.turbconv_model isa PrognosticEDMFX
    is_noneq = p.atmos.microphysics_model isa NonEquilibriumMicrophysics
    _compute_column_lts!(
        out, Y, p, thermo_params, Val(is_edmf), Val(is_noneq),
    )
    return out
end

function _compute_sgs_ginv_diag!(out, Y, p)
    FT = eltype(p.params)
    Π_0 = FT(CAP.sgs_fidelity_horiz_lts_min(p.params))
    ΔΠ_0 = FT(CAP.sgs_fidelity_horiz_lts_width(p.params))
    if ΔΠ_0 <= zero(FT)
        @. out = one(FT)
        return out
    end
    _compute_sgs_pilts_diag!(out, Y, p)
    @. out = _sgs_smoothstep5((out - Π_0) / ΔΠ_0)
    return out
end

@inline function _sgs_diag_env_spec(
    ρ_gm,
    sgsʲs_k,
    r_spec,
    spec0,
    sym_name,
    turbconv_model,
    ::Val{is_noneq},
) where {is_noneq}
    FT = typeof(ρ_gm)
    z_FT = zero(FT)
    if is_noneq
        ρa⁰_k = ρa⁰(ρ_gm, sgsʲs_k, turbconv_model)
        weight⁰ = sgs_weight_function(ρa⁰_k / ρ_gm, turbconv_model.a_half)
        return max(
            z_FT,
            specific_env_value(sym_name, r_spec, ρ_gm, sgsʲs_k, ρa⁰_k, weight⁰),
        )
    end
    return max(z_FT, spec0)
end

@inline function _sgs_diag_wup_raw_val(
    sgsʲs_k,
    Φ_k,
    p_k,
    T_min_sgs,
    thermo_params,
    mp_model,
    tc_params,
    σ_abs,
    ::Val{use_updraft_α},
) where {use_updraft_α}
    FT = typeof(p_k)
    z_FT = zero(FT)
    use_updraft_α || return z_FT
    _, _, _, afL, a_sum = _updraft_cf_and_fidelity_terms(
        sgsʲs_k, Φ_k, p_k, T_min_sgs, thermo_params,
        mp_model, tc_params, σ_abs, Val(true),
    )
    return afL / max(a_sum, floatmin(FT))
end

@inline function _sgs_diag_wup_val(
    sgsʲs_k,
    Φ_k,
    p_k,
    T_mean,
    ql_e,
    qi_e,
    T_min_sgs,
    thermo_params,
    mp_model,
    tc_params,
    σ_abs,
    v_up::Val{use_updraft_α},
) where {use_updraft_α}
    W_up_raw = _sgs_diag_wup_raw_val(
        sgsʲs_k, Φ_k, p_k, T_min_sgs, thermo_params,
        mp_model, tc_params, σ_abs, v_up,
    )
    λ_env = TD.liquid_fraction(thermo_params, T_mean, ql_e, qi_e)
    return W_up_raw * λ_env
end

@inline function _sgs_diag_wst_val(
    sgsʲs_k,
    Φ_k,
    p_k,
    ql_e,
    qi_e,
    T_min_sgs,
    thermo_params,
    mp_model,
    tc_params,
    σ_abs,
    φ_ref,
    ::Val{use_updraft_α},
) where {use_updraft_α}
    FT = typeof(p_k)
    use_updraft_α || return one(FT)
    _, _, aq, _, a_sum = _updraft_cf_and_fidelity_terms(
        sgsʲs_k, Φ_k, p_k, T_min_sgs, thermo_params,
        mp_model, tc_params, σ_abs, Val(true),
    )
    return _updraft_stratiform_share_weight(φ_ref, aq, a_sum, ql_e + qi_e)
end

function _compute_diag_qq_raw!(buf_qq_raw, Y, p, cov, has_tke)
    (; ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z, ᶜl_mix, ᶜhgrad_inv_q) = p.precomputed
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜΔz = Fields.Δz_field(axes(Y.c))
    z_sfc_f = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶜρ_tke = has_tke ? Y.c.ρtke : Y.c.ρ
    DataLayouts.foreach_column(
        buf_qq_raw, ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z, ᶜl_mix,
        Y.c.ρ, ᶜρ_tke, ᶜhgrad_inv_q, ᶜlg, ᶜΔz, z_sfc_f,
    ) do o_col, bg_col, dθ_col, dq_col, lmix_col,
        ρ_col, rtke_col, iq_col, lg_col, Δz_col, zs_col

        o_fv = Fields.field_values(o_col)
        bg_fv = Fields.field_values(bg_col)
        dθ_fv = Fields.field_values(dθ_col)
        dq_fv = Fields.field_values(dq_col)
        lmix_fv = Fields.field_values(lmix_col)
        ρ_fv = Fields.field_values(ρ_col)
        rtke_fv = Fields.field_values(rtke_col)
        iq_fv = Fields.field_values(iq_col)
        lg_fv = Fields.field_values(lg_col)
        Δz_fv = Fields.field_values(Δz_col)
        z_sfc = @inbounds Fields.field_values(zs_col)[]
        nc = Spaces.nlevels(axes(ρ_col))
        FT = typeof(z_sfc)
        z_FT = zero(FT)

        @inbounds for k in 1:nc
            k_lo = nc >= 2 ? (k == 1 ? 2 : k) : 2
            k_hi = nc >= 2 ? (k == nc ? nc : k + 1) : 1
            f_θ_lo = dθ_fv[k_lo]
            f_θ_hi = dθ_fv[k_hi]
            f_q_lo = dq_fv[k_lo]
            f_q_hi = dq_fv[k_hi]
            ∂q∂z = harmonic_mean(f_q_lo, f_q_hi)
            bg_c = bg_fv[k]
            N²_disp = max(
                dry_N²(bg_c, f_θ_lo, f_q_lo),
                dry_N²(bg_c, f_θ_hi, f_q_hi),
            )
            tke_pos = has_tke ? max(specific(rtke_fv[k], ρ_fv[k]), z_FT) : z_FT
            κ_b_eff = cov.κ_b_per_tke * tke_pos
            z_k = lg_fv[k].coordinates.z
            l_mix_disp = buoyancy_bounded_mixing_length(lmix_fv[k], κ_b_eff, N²_disp)
            l_d = _sgs_displacement_length(
                l_mix_disp, κ_b_eff, N²_disp, cov.c_b_κ_min, cov.τ_0,
                z_k - z_sfc, Δz_fv[k], Val(true),
            )
            ℓ_v_q² = cov.two_c_σ * l_d^2
            o_fv[k] = displacement_covariance(cov.ℓ_h_q², ℓ_v_q², iq_fv[k], ∂q∂z, ∂q∂z)
        end
    end
    return buf_qq_raw
end

@inline function _sgs_diag_fh_point(
    qq_raw, T_mean, p_k, q_mean, ql_e, qi_e, TT, qq, corr, iq, iθ, iθq,
    cov, diag_corr::Bool, thermo_params,
)
    FT = typeof(qq_raw)
    ρ_env = max(eps(FT), TD.air_density(thermo_params, T_mean, p_k, q_mean, ql_e, qi_e))
    θ_li_mean = TD.liquid_ice_pottemp(thermo_params, T_mean, ρ_env, q_mean, ql_e, qi_e)
    ∂T_∂θ = ∂T_∂θ_li(thermo_params, T_mean, θ_li_mean, ql_e, qi_e, q_mean, ρ_env)
    γ_k = FT(TD.∂q_vap_sat_∂T(thermo_params, T_mean, ρ_env))
    σ_S = _sgs_linear_sigma_S_given_γ(γ_k, TT, qq, corr)
    return _sgs_horiz_variance_share(
        cov.ℓ_h_q², cov.ℓ_h_θ², cov.ℓ_h_θq, iq, iθ, iθq,
        γ_k, ∂T_∂θ, qq_raw, (cov.r_max * q_mean)^2, σ_S, diag_corr, cov.corr_fallback,
    )
end

@inline function _sgs_diag_s1fac_point(
    f_h, W_up_raw, w_st_share, T_mean, p_k, q_mean, ql_e, qi_e,
    lg_k, z_sfc, Π_lts, cov,
    use_horiz_updraft_gate::Bool, use_horiz_stratiform_weight::Bool,
    thermo_params,
)
    FT = typeof(f_h)
    z_FT = zero(FT)
    ρ_env = max(eps(FT), TD.air_density(thermo_params, T_mean, p_k, q_mean, ql_e, qi_e))
    λ_env = TD.liquid_fraction(thermo_params, T_mean, ql_e, qi_e)
    ref_H = max(p_k / (ρ_env * cov.grav), floatmin(FT))
    Π_5 = max(lg_k.coordinates.z - z_sfc, z_FT) / ref_H
    G_bl, G_inv = _sgs_horiz_bl_inv_gates(Π_lts, cov.Π_lts0, cov.ΔΠ_lts0, Π_5)
    return _sgs_horiz_fidelity_factor_given_gates(
        cov.c_h, f_h, λ_env, w_st_share, G_bl, G_inv,
        use_horiz_updraft_gate, W_up_raw, use_horiz_stratiform_weight,
    )
end

function _compute_sgs_diag_3d!(::Val{Kind}, out, Y, p) where {Kind}
    FT = eltype(p.params)
    thermo_params = CAP.thermodynamics_params(p.params)
    turbconv_model = p.atmos.turbconv_model
    microphysics_model = p.atmos.microphysics_model
    is_edmf = turbconv_model isa PrognosticEDMFX
    is_noneq = microphysics_model isa NonEquilibriumMicrophysics
    use_updraft_α =
        p.atmos.sgs_variance_fidelity_model isa UpdraftVarianceFidelity &&
        is_edmf &&
        is_noneq

    cp = _sgs_covariance_params(Y, p, thermo_params)
    c_h = cp.cov.c_h
    uses_hgrad = uses_covariances(p.atmos) && !iszero(cp.c_Δx)

    if Kind === :s1fac && (!uses_hgrad || c_h <= zero(FT))
        @. out = one(FT)
        return out
    end
    if Kind === :fh && !uses_hgrad
        @. out = zero(FT)
        return out
    end
    if (Kind === :wup || Kind === :wst) && !use_updraft_α
        @. out = ifelse(Kind === :wst, one(FT), zero(FT))
        return out
    end

    use_horiz_updraft_gate = cp.use_horiz_updraft_gate
    use_horiz_stratiform_weight = cp.use_horiz_stratiform_weight
    if Kind === :s1fac && !use_updraft_α && use_horiz_updraft_gate
        @. out = one(FT)
        return out
    end

    σ_abs = cloud_fraction_floor(p.params).σ_abs
    T_min_sgs = FT(CAP.T_min_sgs(p.params))
    φ_ref = FT(CAP.sgs_fidelity_updraft_share_ref(p.params))
    (; ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    ᶜΦ = p.core.ᶜΦ
    ᶜρ_ql = is_noneq ? Y.c.ρq_lcl : Y.c.ρ
    ᶜρ_qi = is_noneq ? Y.c.ρq_icl : Y.c.ρ
    r_tp = Ref(thermo_params)
    r_tcm = Ref(turbconv_model)
    r_mpm = Ref(microphysics_model)
    r_tcp = Ref(cp.turbconv_params)
    r_cov = Ref(cp.cov)
    r_noneq = Ref(Val(is_noneq))
    r_up = Ref(Val(use_updraft_α))
    r_ql_name = Ref(@name(q_lcl))
    r_qi_name = Ref(@name(q_icl))
    ᶜql_e = @. _sgs_diag_env_spec(
        Y.c.ρ, Y.c.sgsʲs, ᶜρ_ql, ᶜq_liq⁰, r_ql_name, r_tcm, r_noneq,
    )
    ᶜqi_e = @. _sgs_diag_env_spec(
        Y.c.ρ, Y.c.sgsʲs, ᶜρ_qi, ᶜq_ice⁰, r_qi_name, r_tcm, r_noneq,
    )

    if Kind === :wup
        @. out = _sgs_diag_wup_val(
            Y.c.sgsʲs, ᶜΦ, ᶜp, ᶜT⁰, ᶜql_e, ᶜqi_e, T_min_sgs,
            r_tp, r_mpm, r_tcp, σ_abs, r_up,
        )
        return out
    end
    if Kind === :wst
        @. out = _sgs_diag_wst_val(
            Y.c.sgsʲs, ᶜΦ, ᶜp, ᶜql_e, ᶜqi_e, T_min_sgs,
            r_tp, r_mpm, r_tcp, σ_abs, φ_ref, r_up,
        )
        return out
    end

    diag_corr = p.atmos.tq_correlation_model isa DiagnosedTqCorrelation
    has_tke = hasproperty(Y.c, :ρtke)
    (; ᶜq′q′, ᶜT′T′, ᶜcorr_Tq, ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq) =
        p.precomputed
    buf_qq_raw = Kind === :fh ? out : similar(out)
    _compute_diag_qq_raw!(buf_qq_raw, Y, p, cp.cov, has_tke)

    if Kind === :fh
        @. out = _sgs_diag_fh_point(
            buf_qq_raw, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜql_e, ᶜqi_e,
            ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq,
            r_cov, diag_corr, r_tp,
        )
        return out
    end

    buf_fh = @. _sgs_diag_fh_point(
        buf_qq_raw, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜql_e, ᶜqi_e,
        ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜhgrad_inv_q, ᶜhgrad_inv_θ, ᶜhgrad_inv_θq,
        r_cov, diag_corr, r_tp,
    )
    buf_wup_raw = @. _sgs_diag_wup_raw_val(
        Y.c.sgsʲs, ᶜΦ, ᶜp, T_min_sgs, r_tp, r_mpm, r_tcp, σ_abs, r_up,
    )
    buf_wst = @. _sgs_diag_wst_val(
        Y.c.sgsʲs, ᶜΦ, ᶜp, ᶜql_e, ᶜqi_e, T_min_sgs, r_tp, r_mpm, r_tcp,
        σ_abs, φ_ref, r_up,
    )
    Π_lts_field = if cp.cov.ΔΠ_lts0 > zero(FT)
        buf = Fields.zeros(FT, Spaces.horizontal_space(axes(Y.c)))
        _compute_column_lts!(
            buf, Y, p, thermo_params, Val(is_edmf), Val(is_noneq),
        )
        buf
    else
        Fields.level(Y.c.ρ, 1)
    end
    ᶜlg = Fields.local_geometry_field(Y.c)
    z_sfc_f = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    Π_lts_3d = cp.cov.ΔΠ_lts0 > zero(FT) ? Π_lts_field : zero(FT)
    @. out = _sgs_diag_s1fac_point(
        buf_fh, buf_wup_raw, buf_wst, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜql_e, ᶜqi_e,
        ᶜlg, z_sfc_f, Π_lts_3d, r_cov,
        use_horiz_updraft_gate, use_horiz_stratiform_weight, r_tp,
    )
    return out
end

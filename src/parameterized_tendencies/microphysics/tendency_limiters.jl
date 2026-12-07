# ============================================================================
# Tendency Limiters for Microphysics
# ============================================================================
# Functions for limiting source/sink terms to prevent numerical instabilities
# and unphysical negative values in water species.

"""
    limit(q, dt, n::Int)

Compute the largest depletion rate of `q` that one of `n` competing sinks may apply.

Each sink is allowed at most a fraction `1/n` of the available quantity per
timestep, so that `n` simultaneous sinks cannot together drive `q` negative in one
step. Negative `q` is treated as zero.

# Arguments

  - `q`: Available quantity, e.g. a specific humidity [kg/kg].
  - `dt`: Model timestep [s].
  - `n::Int`: Number of sinks splitting the available quantity [-].

# Returns

`max(0, q) / (dt · n)`, a non-negative rate [kg/kg/s].

# Examples

```julia
# Rain has three sinks (evaporation, accretion, self-collection), so each may
# consume at most a third of the available rain per timestep.
max_rate = limit(q_rai, dt, 3)
```
"""
@inline function limit(q, dt, n::Int)
    return max(zero(q), q) / dt / n
end

"""
    limit_sink(S, q, dt, n = 3)

Clip a sink tendency so it cannot deplete more than its share of `q`.

Sign convention: `S < 0` is a sink and is clipped in magnitude at
```limit``(q, dt, n)```; `S ≥ 0` is a source and passes through unchanged.

# Arguments

  - `S`: Raw tendency, source or sink [kg/kg/s].
  - `q`: Available quantity [kg/kg].
  - `dt`: Model timestep [s].
  - `n`: Number of competing sinks, default `3` [-].

# Returns

`-min(-S, limit(q, dt, n))` when `S < 0`, otherwise `S` [kg/kg/s].

# Examples

```julia
# Limit rain evaporation to the available rain.
S_evap_limited = limit_sink(S_evap, q_rai, dt, 3)
```
"""
@inline function limit_sink(S, q, dt, n = 3)
    return ifelse(S < zero(S), -min(-S, limit(q, dt, n)), S)
end

# ============================================================================
# 0M Tendency Limiting
# ============================================================================
"""
    apply_0m_tendency_limit(dq_tot_dt, q_tot, dt)

Limit the 0-moment total-water sink to the available `q_tot`.

Thin wrapper over `limit_sink` with the default three competing sinks.
Called from `microphysics_tendencies_0m`.
"""
@inline function apply_0m_tendency_limit(dq_tot_dt, q_tot, dt)
    return limit_sink(dq_tot_dt, q_tot, dt)
end

# ============================================================================
# 1M Tendency Limiting
# ============================================================================
# For 1M microphysics we use average bulk tendencies over dt from CloudMicrophysics
# which preserves positivity of specific humidities.

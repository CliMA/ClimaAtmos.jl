#####
##### Rayleigh sponge
#####

# Sponge profile `sin²(π (z - zd) / (2 (zmax - zd)))` above `zd`, shared by the
# Rayleigh and viscous sponges; zero at and below `zd` and where `zd ≥ zmax`.
function sponge_profile(zd, z, zmax)
    in_sponge = (z > zd) & (zmax > zd)
    ξ = ifelse(in_sponge, (z - zd) / (zmax - zd), zero(z))
    return sinpi(ξ / 2)^2
end

"""
    β_rayleigh_uₕ(s::RayleighSponge, z, zmax)
    β_rayleigh_u₃(s::RayleighSponge, z, zmax)
    β_rayleigh_tracer(s::RayleighSponge, z, zmax)

Return the Rayleigh damping rate ``β(z) = α · sin²(π (z - zd) / (2 (zmax - zd)))``
for `z > zd` and zero below (and zero everywhere when `zd ≥ zmax`), where `α` is
the variable-specific damping coefficient (`s.α_uₕ`, `s.α_w`, or `s.α_tracer`)
[1/s].

# Arguments

  - `s`: The `RayleighSponge` model, with lower damping height `zd` [m].
  - `z`: Altitude [m].
  - `zmax`: Domain top height [m].
"""
β_rayleigh_uₕ(s::RayleighSponge, z, zmax) = s.α_uₕ * sponge_profile(s.zd, z, zmax)
β_rayleigh_u₃(s::RayleighSponge, z, zmax) = s.α_w * sponge_profile(s.zd, z, zmax)
β_rayleigh_tracer(s::RayleighSponge, z, zmax) =
    s.α_tracer * sponge_profile(s.zd, z, zmax)

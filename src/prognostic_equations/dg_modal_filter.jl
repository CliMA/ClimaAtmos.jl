import ClimaCore: Quadratures, Grids

"""
    DGModalFilterCache(Y, τ)

Cache of `dg_modal_filter!`: the e-folding time `τ` [s] of the highest
horizontal Legendre mode, the interpolations from the element GLL points to
the Gauss points of that mode (its zeros) and back for the center and face
spaces of `Y`, and buffers for the truncated fields.
"""
struct DGModalFilterCache{FT, CD, CU, FD, FU, CS, CV, FV}
    τ::FT
    ᶜto_gauss::CD
    ᶜfrom_gauss::CU
    ᶠto_gauss::FD
    ᶠfrom_gauss::FU
    ᶜscalar::CS
    ᶜuₕ::CV
    ᶠu₃::FV
end
Adapt.@adapt_structure DGModalFilterCache

function DGModalFilterCache(Y, τ)
    ᶜspace = axes(Y.c)
    hspace = Spaces.horizontal_space(ᶜspace)
    Nq = Quadratures.degrees_of_freedom(Spaces.quadrature_style(hspace))
    gauss_hspace = Spaces.SpectralElementSpace2D(
        Spaces.topology(hspace),
        Quadratures.GL{Nq - 1}();
        discretization = Grids.DG(),
    )
    ᶜgauss_space = Spaces.ExtrudedFiniteDifferenceSpace(
        gauss_hspace,
        Spaces.FiniteDifferenceSpace(ᶜspace),
    )
    return DGModalFilterCache(
        τ,
        Operators.Interpolate(ᶜgauss_space),
        Operators.Interpolate(ᶜspace),
        Operators.Interpolate(Spaces.face_space(ᶜgauss_space)),
        Operators.Interpolate(axes(Y.f)),
        similar(Y.c.ρ),
        similar(Y.c.uₕ),
        similar(Y.f.u₃),
    )
end

"""
    dg_modal_filter!(Y, p, filter)

Damp the highest horizontal Legendre mode of each DG element by the factor
`exp(-Δt / τ)` per call, in place. A degree-`N` element polynomial
interpolated to the `N` Gauss points and back to the GLL points loses exactly
its degree-`N` mode in each horizontal direction; the filter relaxes the
state toward that truncation. `ρ`, `ρe_tot` and the tracers are filtered as
`J`-weighted densities, which conserves each element's mass, energy and tracer
mass to round-off; `uₕ` and `u₃` are filtered by component. EDMF subdomain
variables and `ρtke` are not filtered. No-op when `filter` is `nothing`.
"""
dg_modal_filter!(Y, p, ::Nothing) = nothing
NVTX.@annotate function dg_modal_filter!(Y, p, filter::DGModalFilterCache)
    (; ᶜto_gauss, ᶜfrom_gauss, ᶠto_gauss, ᶠfrom_gauss) = filter
    damping = -expm1(-p.dt / filter.τ)
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶜJχ = filter.ᶜscalar
    names = (:ρ, :ρe_tot, Base.filter(is_tracer_var, propertynames(Y.c))...)
    foreach(names) do name
        ᶜχ = getproperty(Y.c, name)
        @. ᶜJχ = ᶜfrom_gauss(ᶜto_gauss(ᶜJ * ᶜχ))
        @. ᶜχ -= damping * (ᶜχ - ᶜJχ / ᶜJ)
    end
    ᶜuₕ = filter.ᶜuₕ
    @. ᶜuₕ = ᶜfrom_gauss(ᶜto_gauss(Y.c.uₕ))
    @. Y.c.uₕ -= damping * (Y.c.uₕ - ᶜuₕ)
    ᶠu₃ = filter.ᶠu₃
    @. ᶠu₃ = ᶠfrom_gauss(ᶠto_gauss(Y.f.u₃))
    @. Y.f.u₃ -= damping * (Y.f.u₃ - ᶠu₃)
    return nothing
end

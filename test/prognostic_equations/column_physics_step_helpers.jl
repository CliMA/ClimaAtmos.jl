# Shared helpers for column physics step unit tests.
using Test
using Dates
using LinearAlgebra
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaAtmos: TD, SA
import ClimaTimeSteppers as CTS
import ClimaCore:
    Domains, Fields, Geometry, Grids, Meshes, Spaces, Topologies, Operators, DataLayouts
import ClimaCore.Geometry: ⊗
import ClimaCore.MatrixFields

# ============================================================================
# Test helpers
# ============================================================================

function _build_sim(
    FT;
    grid = nothing,
    z_elem = 10,
    z_max = FT(3000),
    z_stretch = false,
    vertical_diffusion = nothing,
    smagorinsky_lilly = nothing,
    turbconv_model = nothing,
    edmfx_model = CA.EDMFXModel(;
        scale_blending_method = CA.SmoothMinimumBlending(),
    ),
    microphysics_model = CA.EquilibriumMicrophysics0M(),
    surface_setup = CA.AtmosSurface(),
    disable_surface_flux_tendency = true,
    advection_test = false,
    dt = FT(60),
    sgs_quadrature = CA.SGSQuadrature(FT; distribution = CA.GridMeanSGS()),
    numerics = CA.AtmosNumerics(),
    params = nothing,
)
    ctx = ClimaComms.SingletonCommsContext()
    g = isnothing(grid) ? CA.ColumnGrid(FT; context = ctx, z_elem, z_max, z_stretch) : grid
    params = isnothing(params) ? CA.ClimaAtmosParameters(FT; microphysics_model) : params
    model = CA.AtmosModel(
        g;
        params,
        vertical_diffusion,
        smagorinsky_lilly,
        turbconv_model,
        edmfx_model,
        microphysics_model,
        surface = surface_setup,
        disable_surface_flux_tendency,
        sgs_quadrature,
        advection_test,
        numerics,
    )
    Y = CA.initial_state(model)
    p = CA.build_cache(
        Y,
        model,
        model.params,
        dt,
        DateTime(2010, 1, 1),
        nothing,
    )
    return (; Y, p)
end

@noinline function _alloc_check(f::F, args::Vararg{Any, N}) where {F, N}
    f(args...)  # warmup
    return @allocated f(args...)
end

# With `--check-bounds=yes`, the `BoundsError` branches of the SGS node arrays
# (`local_sgs_nodes`) reference them, which puts the arrays on the heap in 1M
# steps with SGS quadrature.
const SKIPS_SGS_ALLOCS = Base.JLOptions().check_bounds == 1

_is_cpu(field) = ClimaComms.device(field) isa ClimaComms.AbstractCPUDevice

function _col_sum(field, ᶜJ)
    return sum(Array(parent(field .* ᶜJ)))
end

function _with_cache(
    p::CA.AtmosCache;
    atmos = p.atmos,
    dt = p.dt,
    params = p.params,
)
    vals = map(fieldnames(CA.AtmosCache)) do f
        f === :atmos ? atmos :
        (f === :dt ? dt : (f === :params ? params : getfield(p, f)))
    end
    return CA.AtmosCache(vals...)
end

# ============================================================================
# Tests
# ============================================================================

# Horizontal surface area `ᶠJ ∂ξ³/∂x³` of a face.
_surface_area(ᶠlg) = ᶠlg.J * parent(ᶠlg.∂ξ∂x)[end]

# Column-kernel harness for testing `_commit_fct_and_repair_nonnegativity!` on
# both CPU and CUDA GPUs.
struct _TestCommitFctRepairKernel{FT}
    Δt::FT
end

@inline function (op::_TestCommitFctRepairKernel{FT})(
    ᶜρχ,
    ᶜχ1,
    ᶠA0,
    ᶜρa1,
    ᶜJ,
    ᶜlvl1,
    ᶜtake,
    ᶜfill,
) where {FT}
    CA._commit_fct_and_repair_nonnegativity!(
        Val(true),
        ᶜρχ,
        ᶜχ1,
        ᶠA0,
        ᶜρa1,
        ᶜJ,
        ᶜlvl1,
        ᶜtake,
        ᶜfill,
        op.Δt,
    )
    return nothing
end

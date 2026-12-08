# Temporary check (not for merging): the loops of `set_updraft_microphysics_tendency_cache!`
# (`CA.UPDRAFT_MP_MODE`) on one state, after STEPS0 steps of a ClimaAtmos configuration and
# with the draft condensate set to smooth patterns. Every mode is compared with the column
# loop that reads the stored draft velocities (:column_stored), which also runs twice to check
# that it is deterministic. The differences are split by their size in units in the last
# place. With FMA=off, the NVPTX back-end compiles every kernel without multiply-add
# contraction, so it emits `mul.rn` and `add.rn`, which ptxas does not fuse.
import ClimaComms
ClimaComms.@import_required_backends
import CUDA
const GPUCompiler =
    Base.loaded_modules[Base.PkgId(Base.UUID("61eb1bfa-7361-4325-ad38-22787b887f55"), "GPUCompiler")]
fma = get(ENV, "FMA", "on")
if fma == "off"
    GPUCompiler.NVPTXCompileOptions(cpu::Cstring, major::Integer, minor::Integer, is64::Bool,
        opt::Int, ::Bool, verbose::Bool) =
        GPUCompiler.NVPTXCompileOptions(cpu, Cuint(major), Cuint(minor), Cint(is64), Cint(opt),
            Cint(0), Cint(verbose))
end

function muladd_probe!(out, a, b, c)
    @inbounds out[1] = a[1] * b[1] + c[1]
    return nothing
end
x = CUDA.ones(Float32, 1)
ptx = sprint(io -> CUDA.@device_code_ptx io = io CUDA.@cuda muladd_probe!(x, x, x, x))
probe = filter(l -> occursin(r"(fma|mul|add)[.a-z]*\.f32", l), split(ptx, '\n'))
println("FMA=$fma multiply-add probe: ", join(strip.(probe), " | "))

import ClimaAtmos as CA
import ClimaCore: DataLayouts, Fields
import ClimaTimeSteppers as CTS

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
foreach(_ -> CTS.step!(integrator), 1:parse(Int, get(ENV, "STEPS0", "3")))
(Y, p) = (integrator.u, integrator.p)
(; microphysics_model, turbconv_model) = p.atmos
modes = (:column_stored, :column, :slab, :slab_nocap, :point_stored, :broadcast_stored)
function tendencies(mode)
    CA.UPDRAFT_MP_MODE[] = mode
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
    return Array(parent(p.precomputed.ᶜmp_tendencyʲs))
end

(; lat, long, z) = Fields.coordinate_field(Y.c)
sgs = Y.c.sgsʲs.:1
@. sgs.q_lcl = 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
@. sgs.q_icl = 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
@. sgs.q_rai = 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
@. sgs.q_sno = 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))

results = Dict(mode => tendencies(mode) for mode in modes)
rerun = tendencies(:column_stored)
reference = results[:column_stored]
ulps(a, b) = abs(Float64(a) - Float64(b)) / eps(max(abs(a), abs(b)))
println("FMA=$fma tendencies of size ", size(reference),
    " (levels, i, j, components, elements), ", count(!iszero, reference), " nonzero, max |value| ",
    maximum(abs, filter(isfinite, reference)))
for (name, result) in ((:column_stored_rerun, rerun), map(m -> (m, results[m]), modes[2:end])...)
    pairs = filter(((a, b),) -> !isequal(a, b), collect(zip(result, reference)))
    finite = filter(((a, b),) -> isfinite(a) && isfinite(b), pairs)
    d = map(((a, b),) -> ulps(a, b), finite)
    flips = count(((a, b),) -> iszero(a) != iszero(b) || signbit(a) != signbit(b), finite)
    maxrel = maximum(((a, b),) -> abs(a - b) / max(abs(a), abs(b)), finite; init = 0.0f0)
    println("FMA=$fma ", rpad(string(name), 20), " differs at ", length(pairs), " values (",
        length(pairs) - length(finite), " not finite): ", count(<=(2), d), " by at most 2 ulps, ",
        count(x -> 2 < x <= 1024, d), " by 3 to 1024 ulps, ", count(>(1024), d),
        " by more; ", flips, " zero or sign flips; max relative difference ", maxrel)
end

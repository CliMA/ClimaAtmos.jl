# Temporary check (not for merging): whether register caps change the results of ClimaAtmos and
# ClimaCore kernels, on the initial state of a ClimaAtmos configuration with smooth patterns of
# condensate in the grid mean and the updrafts. A register cap only changes how ptxas allocates
# registers, so every capped kernel should give the results of the uncapped kernel bitwise.
#
# Part A (PART_A=1) runs the point loop of `set_updraft_microphysics_tendency_cache!`
# (`CA.UPDRAFT_MP_MODE = :point_capvar`) under the register caps in CAPS_A, and under launch
# configurations with other block sizes and waves, comparing each result with the uncapped loop
# and with a rerun. With DUMP=1, it first dumps the code of the loop at caps 60, 63, 64, and none
# (typed and LLVM IR, PTX, SASS) to SURVEY_OUT.
#
# Part B (B_CAPS, separated by spaces) evaluates the precomputed quantities, the implicit
# tendency, and the update and solve of the Jacobian on the same state, and also the remaining
# tendency with B_REMAINING=1. With B_MODE=compile, every kernel is compiled under each cap of
# B_CAPS, which only ptxas sees. With B_MODE=loop, every slice loop without a cap of its own gets
# the cap, which also makes its sub-blocks read their ranks with an opaque instruction. Each
# output is compared with the uncapped evaluation and with a rerun. A cap is not started once the
# job has run for BUDGET_MIN minutes.
const START = time()
import ClimaComms
ClimaComms.@import_required_backends
import CUDA
import LinearAlgebra
import Logging
import ClimaCore
import ClimaAtmos as CA
import ClimaCore: DataLayouts, Fields

const CCEXT = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
const OUT = mkpath(get(ENV, "SURVEY_OUT", "survey"))
const BUDGET = 60 * parse(Float64, get(ENV, "BUDGET_MIN", "75"))
minutes() = round((time() - START) / 60; digits = 1)

struct PtxasLogger <: Logging.AbstractLogger end
Logging.min_enabled_level(::PtxasLogger) = Logging.Debug
Logging.shouldlog(::PtxasLogger, args...) = true
Logging.catch_exceptions(::PtxasLogger) = true
Logging.handle_message(::PtxasLogger, level, message, args...; kwargs...) =
    message isa AbstractString && startswith(message, "PTX compiler log") &&
    foreach(l -> occursin(r"registers|spill|stack", l) && println("    ", strip(l)),
        split(message, '\n'))

# Register caps of every kernel compilation (COMPILE_CAP) and of every slice loop without a cap
# of its own (LOOP_CAP); `nothing` keeps the caps of the code. Both are read on the host, where
# kernels are compiled and launched. With B_MODE=loop, the sub-blocks of every slice loop without
# a cap of its own read their ranks with an opaque instruction, as those of capped loops do, in the
# uncapped evaluation too. Kernels call with_register_cap for nested loops, so its result is a
# constant instead of a value read from LOOP_CAP.
const COMPILE_CAP = Ref{Union{Nothing, Int}}(nothing)
const LOOP_CAP = Ref{Union{Nothing, Int}}(nothing)
@eval CCEXT maxregs_kwarg(::Nothing) =
    isnothing($COMPILE_CAP[]) ? (;) : (; maxregs = $COMPILE_CAP[])
@eval CCEXT maxregs_kwarg(maxregs::Int) = (; maxregs = something($COMPILE_CAP[], maxregs))
@eval CCEXT register_cap(::Val{:auto}, _) = $LOOP_CAP[]
if get(ENV, "B_MODE", "compile") == "loop"
    @eval DataLayouts.with_register_cap(::CCEXT.ThisSubBlock{N, B}, ::Val{:auto}) where {N, B} =
        CCEXT.ThisSubBlock{N, B, true}()
end
# Launch configurations with blocks of at most `threads` threads, from here on.
function limit_block_threads!(threads)
    CCEXT.DEVICE_ATTRIBUTE_CACHE[] =
        merge(CCEXT.device_attributes(), (; max_threads_per_block = threads))
    empty!(CCEXT.LAUNCH_CONFIGURATION_CACHE)
end
const DEFAULT_MAX_THREADS = CCEXT.device_attributes().max_threads_per_block

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
(Y, p, t) = (integrator.u, integrator.p, integrator.t)
(; microphysics_model, turbconv_model) = p.atmos
println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()),
    ", set up after ", minutes(), " min")

(; lat, long, z) = Fields.coordinate_field(Y.c)
lcl = @. 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
icl = @. 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
rai = @. 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
sno = @. 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))
sgs = Y.c.sgsʲs.:1
sgs.q_lcl .= lcl
sgs.q_icl .= icl
sgs.q_rai .= rai
sgs.q_sno .= sno
@. Y.c.ρq_lcl = Y.c.ρ * lcl / 2
@. Y.c.ρq_icl = Y.c.ρ * icl / 2
@. Y.c.ρq_rai = Y.c.ρ * rai / 2
@. Y.c.ρq_sno = Y.c.ρ * sno / 2

ulps(a, b) = abs(Float64(a) - Float64(b)) / eps(max(abs(a), abs(b)))
function difference(result, base)
    pairs = filter(((a, b),) -> !isequal(a, b), collect(zip(result, base)))
    finite = filter(((a, b),) -> isfinite(a) && isfinite(b), pairs)
    d = map(((a, b),) -> ulps(a, b), finite)
    return (; count = length(pairs), nonfinite = length(pairs) - length(finite),
        within_2_ulps = count(<=(2), d))
end
report(label, result, base) = println(rpad(label, 58), " ", difference(result, base))
over_budget(label) = time() - START > BUDGET && (println("skipped (over budget): $label"); true)

## Part A: the updraft microphysics point loop

function updraft(mode, cap = 64)
    CA.UPDRAFT_MP_MODE[] = mode
    CA.UPDRAFT_MP_CAP[] = cap
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
    return Array(parent(p.precomputed.ᶜmp_tendencyʲs))
end
seen_configs = Set(keys(CCEXT.LAUNCH_CONFIGURATION_CACHE))
function new_configs()
    new = setdiff(keys(CCEXT.LAUNCH_CONFIGURATION_CACHE), seen_configs)
    union!(seen_configs, new)
    return [CCEXT.LAUNCH_CONFIGURATION_CACHE[k] for k in new]
end
function logged_updraft(label, args...)
    println("$label: compiling and running")
    result = Logging.with_logger(() -> updraft(args...), PtxasLogger())
    foreach(c -> println("    launch: ", c), new_configs())
    return result
end
function check_updraft(label, reference, args...)
    over_budget(label) && return nothing
    first_run = logged_updraft(label, args...)
    report("$label vs no cap", first_run, reference)
    report("$label, run 2 vs run 1", updraft(args...), first_run)
end
# CUDA.@device_code returns nothing, so the result of `f` is kept in a Ref.
function dumped(f, name)
    get(ENV, "DUMP", "0") == "1" || return f()
    result = Ref{Any}()
    CUDA.@device_code dir = joinpath(OUT, name) (result[] = f())
    return result[]
end

if get(ENV, "PART_A", "0") == "1"
    println("--- Part A: updraft microphysics point loop, after ", minutes(), " min")
    CA.set_precomputed_quantities!(Y, p, t)
    reference = dumped("updraft_nocap") do
        logged_updraft("point, no cap", :point_nocap)
    end
    report("point, no cap, run 2 vs run 1", updraft(:point_nocap), reference)
    for cap in (60, 63, 64)
        first_run = dumped("updraft_cap$cap") do
            logged_updraft("point cap $cap", :point_capvar, cap)
        end
        report("point cap $cap vs no cap", first_run, reference)
        report("point cap $cap, run 2 vs run 1", updraft(:point_capvar, cap), first_run)
    end
    for cap in parse.(Int, split(get(ENV, "CAPS_A", "")))
        check_updraft("point cap $cap", reference, :point_capvar, cap)
    end
    for threads in (256, 64, 32)
        limit_block_threads!(threads)
        for cap in (60, 64)
            check_updraft("point cap $cap, blocks of at most $threads", reference,
                :point_capvar, cap)
        end
    end
    limit_block_threads!(DEFAULT_MAX_THREADS)
    for waves in (2, 8)
        CCEXT.MAX_WAVES[] = waves
        for cap in (60, 64)
            check_updraft("point cap $cap, $waves waves", reference, :point_capvar, cap)
        end
    end
    CCEXT.MAX_WAVES[] = 1
    CA.UPDRAFT_MP_MODE[] = :slab
end

## Part B: tendencies and Jacobian under global caps

const B_CAPS = parse.(Int, split(get(ENV, "B_CAPS", "")))
if !isempty(B_CAPS)
    mode = Symbol(get(ENV, "B_MODE", "compile"))
    with_remaining = get(ENV, "B_REMAINING", "0") == "1"
    println("--- Part B: $mode caps $B_CAPS, remaining tendency: $with_remaining, after ",
        minutes(), " min")
    Y0 = copy(Y)
    precomputed_fields = filter(x -> x isa Fields.Field, collect(values(p.precomputed)))
    precomputed0 = map(copy, precomputed_fields)
    (Yₜ, Yₜ_lim, ΔY, R) = (similar(Y), similar(Y), similar(Y), similar(Y))
    jacobian = try
        integrator.sol.prob.f.T_imp!.jac_prototype
    catch err
        println("no Jacobian: ", sprint(showerror, err))
        nothing
    end
    dtγ = eltype(Y)(integrator.dt) / 2
    named_arrays(prefix, fieldvector) = [
        "$prefix.$group.$name" =>
            Array(parent(getproperty(getproperty(fieldvector, group), name))) for
        group in (:c, :f) for name in propertynames(getproperty(fieldvector, group))
    ]
    function evaluate()
        Y .= Y0
        foreach(copyto!, precomputed_fields, precomputed0)
        results = Pair{String, Array}[]
        CA.set_precomputed_quantities!(Y, p, t)
        for (name, value) in pairs(p.precomputed)
            value isa Fields.Field && push!(results, "precomputed.$name" => Array(parent(value)))
        end
        if with_remaining
            Yₜ .= 0
            Yₜ_lim .= 0
            CA.remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)
            append!(results, named_arrays("remaining", Yₜ))
            append!(results, named_arrays("remaining_lim", Yₜ_lim))
        end
        Yₜ .= 0
        CA.implicit_tendency!(Yₜ, Y, p, t)
        append!(results, named_arrays("implicit", Yₜ))
        if !isnothing(jacobian)
            R .= Yₜ
            CA.update_jacobian!(jacobian, Y, p, dtγ, t)
            LinearAlgebra.ldiv!(ΔY, jacobian, R)
            append!(results, named_arrays("solve", ΔY))
        end
        CUDA.synchronize()
        return results
    end
    function compare(label, results, base)
        differing =
            [(name, difference(r, b)) for ((name, r), (_, b)) in zip(results, base) if r != b]
        println(rpad(label, 40), " ", length(differing), " of ", length(results),
            " outputs differ")
        for (name, d) in sort(differing; by = x -> -x[2].count)[1:min(end, 15)]
            println("    ", rpad(name, 48), " ", d)
        end
    end
    reference = evaluate()
    println("uncapped evaluation: ", length(reference), " outputs, after ", minutes(), " min")
    compare("uncapped, run 2 vs run 1", evaluate(), reference)
    cap_ref = mode === :loop ? LOOP_CAP : COMPILE_CAP
    for cap in B_CAPS
        over_budget("$mode cap $cap") && continue
        cap_ref[] = cap
        first_run = evaluate()
        println("$mode cap $cap: compiled and evaluated after ", minutes(), " min")
        compare("$mode cap $cap vs no cap", first_run, reference)
        compare("$mode cap $cap, run 2 vs run 1", evaluate(), first_run)
        cap_ref[] = nothing
    end
end
println("done after ", minutes(), " min")

#=
Temporary variant timing driver (experiment branch, not for merging) for flagship AMIP
coupling steps. Takes the arguments of experiments/AMIP/run_simulation.jl, and reads
- COUPLER_DIR: the ClimaCoupler checkout,
- VARIANTS: variants separated by `;`, each `base` or `key=n,key=n` register caps of the loops
  that ClimaAtmos's temporary `loop_maxregs(key)` hooks read, or `waves=n`, the most waves
  of blocks that ClimaCore launches a kernel with (`MAX_WAVES`, 1 by default), or
  `cap:<regex>=n`, a register cap of the loops launched by matching ClimaAtmos functions,
  `capt:<regex>=n`, the same cap with transparent thread ranks in the loops that ClimaAtmos
  does not cap itself,
  or `waves:<regex>=n`, the most waves of blocks of the loops launched by matching
  ClimaAtmos functions,
  or `wavesop:<slab|column|view|level>=n`, the most waves of blocks of the loops over
  slices of that operator,
- ROUNDS (default 3) and STEPS (default 3): the variants are timed in ROUNDS interleaved
  rounds of STEPS profiled coupling steps each,
- VARIANT_OUT: the output TSV of device time per kernel name and variant.
- SHAPE_OUT: the output TSV of device time and launch shapes (blocks, threads per block,
  shared memory, registers, local memory per thread) per kernel name with its source line and variant,
- COMPILE_OUT: the output TSV of compilation time per kernel (setup and the first two
  coupling steps of each variant).
All variants first run two coupling steps each, which compile their kernels.
=#
import CUDA
include(joinpath(ENV["COUPLER_DIR"], "experiments", "AMIP", "code_loading.jl"))
const CA = only(m for (k, m) in Base.loaded_modules if k.name == "ClimaAtmos")
const CC = only(m for (k, m) in Base.loaded_modules if k.name == "ClimaCore")
const CCEXT = Base.get_extension(CC, :ClimaCoreCUDAExt)
const DEFAULT_WAVES = CCEXT.MAX_WAVES[]
# The driver enums are in CUDACore from CUDA.jl 6 on, and in CUDA before.
const L2_FETCH_LIMIT = parentmodule(CUDA.limit).CU_LIMIT_MAX_L2_FETCH_GRANULARITY
const DEFAULT_L2_FETCH = CUDA.limit(L2_FETCH_LIMIT)
@info "Default L2 fetch granularity" DEFAULT_L2_FETCH

# With SUBBLOCK_THREADS=n, every kernel is partitioned into sub-blocks of n threads instead
# of 128-thread sub-blocks, so that a column of more than n points takes n threads (several
# points per thread), while point and slab loops keep their subscopes.
# With FAST_DIV=1, Float32 division on the device is Base.FastMath.div_fast, which the NVPTX
# back end lowers to div.approx.f32 (at most 2 ulp of error for divisors of magnitude 2^-126
# to 2^126), or to a multiplication by the reciprocal of a constant divisor, instead of the
# IEEE division div.rn.f32 and its out-of-line slow path.
if get(ENV, "FAST_DIV", "0") == "1"
    @eval CUDA.@device_override @inline Base.:/(x::Float32, y::Float32) =
        Base.FastMath.div_fast(x, y)
    @info "Fast Float32 division"
end
# With INV_DIV=1, Float32 division on the device is a multiplication by the IEEE reciprocal
# (`x * inv(y)`, rcp.rn.f32 and a multiplication, or a multiplication by the rounded reciprocal of
# a constant divisor) instead of the IEEE division div.rn.f32 and its out-of-line slow path.
if get(ENV, "INV_DIV", "0") == "1"
    @eval CUDA.@device_override @inline Base.:/(x::Float32, y::Float32) =
        x * Core.Intrinsics.div_float(one(y), y)
    @info "Float32 division as multiplication by the reciprocal"
end
# With CONST_DIV=1, Float32 division on the device by a value that LLVM knows as a constant once
# the division is inlined (a parameter in a type parameter, a literal) is a multiplication by its
# rounded reciprocal, and other divisions stay IEEE divisions.
if get(ENV, "CONST_DIV", "0") == "1"
    @inline is_constant(y::Float32) = Base.llvmcall(("""
        declare i1 @llvm.is.constant.f32(float)
        define i8 @entry(float %x) #0 {
          %r = call i1 @llvm.is.constant.f32(float %x)
          %z = zext i1 %r to i8
          ret i8 %z
        }
        attributes #0 = { alwaysinline }
        """, "entry"), UInt8, Tuple{Float32}, y) != 0x00
    @eval CUDA.@device_override @inline Base.:/(x::Float32, y::Float32) =
        $is_constant(y) ? x * Core.Intrinsics.div_float(one(y), y) : Core.Intrinsics.div_float(x, y)
    @info "Float32 division by constants as multiplication by the reciprocal"
end
# With FOLD_MATH=1, CUDA.jl's device overrides of one-argument Float32 and Float64 functions that
# call libdevice (exp, log, cbrt, tanh, gamma, erf, ...) are redefined as foldable. Inference then
# evaluates a call with constant arguments (a parameter in a type parameter, a literal) with the
# host method of the consistent overlay when the kernel is compiled, instead of calling libdevice
# in every evaluation. Calls with other arguments are unchanged.
if get(ENV, "FOLD_MATH", "0") == "1"
    const CUDA_CORE = parentmodule(CUDA.cufunction)
    const SPECIAL_FUNCTIONS = only(m for (k, m) in Base.loaded_modules if k.name == "SpecialFunctions")
    fold_count = 0
    override_line = r"^@device_override (Base|SpecialFunctions)\.(\w+)\(x::(Float32|Float64)\) = ccall\(\"extern (__nv_\w+)\", llvmcall, (?:Cfloat|Cdouble), \((?:Cfloat|Cdouble),\), x\)"
    core_dir = dirname(dirname(pathof(CUDA_CORE)))
    for file in (joinpath(core_dir, "src", "device", "intrinsics", "math.jl"),
            joinpath(core_dir, "ext", "SpecialFunctionsExt.jl")), line in eachline(file)
        m = match(override_line, line)
        isnothing(m) && continue
        owner = m[1] == "Base" ? Base : SPECIAL_FUNCTIONS
        (f, T, symbol) = (Symbol(m[2]), m[3] == "Float32" ? Float32 : Float64, "extern " * m[4])
        @eval CUDA.@device_override Base.@assume_effects :foldable $owner.$f(x::$T) =
            ccall($symbol, llvmcall, $T, ($T,), x)
        global fold_count += 1
    end
    @info "Foldable device math overrides" fold_count
end
# With FAST_CBRT=1, Float32 and Float64 cube roots on the device are `exp2(log2(|x|) / 3)` with the
# sign of `x`, with CUDA's fast exp2 and log2 for Float32 numbers, instead of libdevice's cbrt. The
# overrides are foldable, as are those of ClimaComms.
if get(ENV, "FAST_CBRT", "0") == "1"
    @eval CUDA.@device_override Base.@assume_effects :foldable Base.cbrt(x::Float32) =
        copysign(Base.FastMath.exp2_fast(Base.FastMath.log2_fast(abs(x)) / 3), x)
    @eval CUDA.@device_override Base.@assume_effects :foldable Base.cbrt(x::Float64) =
        copysign(exp2(log2(abs(x)) / 3), x)
    @info "Fast cube roots"
end
# With COLUMN96=1, a slice of 65 to 96 points (a column of 79 centers or 80 faces) takes a
# 96-thread sub-block (three warps, one block) instead of a 128-thread one, whose fourth warp has
# no points: kernels split into 96-thread sub-blocks instead of 128-thread ones, which split into
# 64-thread sub-blocks (then halve as in ClimaCore 1.0.9), and the warp results of a 96-thread
# sub-block combine in four lanes (shuffles need a power-of-two width).
if get(ENV, "COLUMN96", "0") == "1"
    @eval CCEXT @inline DataLayouts.partition(::ThisKernel) = ThisSubBlock{96}()
    @eval CCEXT @inline DataLayouts.partition(::ThisSubBlock{96, B, R}) where {B, R} =
        ThisSubBlock{64, B, R}()
    @eval CCEXT @inline warps_to_threads(::ThisSubBlock{96}) = ThisSubBlock{4}()
    @info "96-thread column sub-blocks"
end
const SUBBLOCK_THREADS = parse(Int, get(ENV, "SUBBLOCK_THREADS", "0"))
if SUBBLOCK_THREADS > 0
    @eval CCEXT @inline DataLayouts.partition(::ThisKernel) = ThisSubBlock{$SUBBLOCK_THREADS}()
    @info "Column sub-blocks of $SUBBLOCK_THREADS threads"
end

# Register caps by the ClimaAtmos function that launches a loop: the host launch of every
# ClimaCore slice loop (`_foreach_slice` of a `ThisHost` scope, as in ClimaCore 1.0.9) reads
# the cap of the first rule `cap:<regex>=<n>` of the variant whose regex matches the name
# of its innermost ClimaAtmos caller, found once per loop body type.
const CAP_RULES = Pair{Regex, Int}[]
const CAPT_RULES = Pair{Regex, Int}[]
const WAVE_RULES = Pair{Regex, Int}[]
# Bytes of unused dynamic shared memory added to the sub-blocks of matching loops (`pad:<regex>=n`),
# which limit the blocks that reside on a multiprocessor (subblock_shmem is only read on the host)
const PAD_RULES = Pair{Regex, Int}[]
const SHMEM_PAD = Ref(0)
const WAVE_OP_RULES = Dict{Symbol, Int}()
op_waves(op) = get(WAVE_OP_RULES, nameof(op), nothing)
const CALLER_OF = Dict{DataType, String}()
function loop_caller(F)
    get!(CALLER_OF, F) do
        st = stacktrace()
        i = findfirst(s -> occursin(r"ClimaAtmos_\w+/src/", string(s.file)), st)
        isnothing(i) ? "" : string(st[i].func, " ", basename(string(st[i].file)), ":", st[i].line)
    end
end
function loop_rule(rules, F)
    isempty(rules) && return nothing
    caller = loop_caller(F)
    for (re, n) in rules
        occursin(re, caller) && return n
    end
    return nothing
end
loop_cap(F) = loop_rule(CAP_RULES, F)
loop_capt(F) = loop_rule(CAPT_RULES, F)
# A negative register cap is the cap of its absolute value with transparent thread ranks, which
# sub-blocks of loops with a positive cap read with an opaque instruction (see thread_rank).
loop_waves(F) = loop_rule(WAVE_RULES, F)
loop_pad(F) = loop_rule(PAD_RULES, F)
# The overrides below are written against ClimaCore 1.0.9; runs whose variants are all `base`
# skip them and use the slice loops of the ClimaCore that the tree resolves.
const HAS_VARIANTS = any(!=("base"), split(get(ENV, "VARIANTS", "base"), ';'))
# ClimaCore with a wave limit per loop (ThisHost{L, R, W}): only `cap:` rules apply.
if HAS_VARIANTS && length(Base.unwrap_unionall(CCEXT.ThisHost).parameters) == 3
    @eval CCEXT subblock_shmem(::ThisSubBlock{N, B}) where {N, B} =
        DynamicShmem(N * B + Main.SHMEM_PAD[], N)
    @eval CCEXT @inline function DataLayouts._foreach_slice(
        scope::ThisHost{L, R0, W}, op::O, f::F, mask, enumerate, serial, args...,
    ) where {L, R0, W, O, F}
        cap = Main.loop_cap(F)
        R = isnothing(cap) ? R0 : cap
        Main.SHMEM_PAD[] = something(Main.loop_pad(F), 0)
        if !unrolled_all(Base.Fix1(has_inferred_slice_size, op), args)
            DataLayouts.unfused_slice_loop(scope, op, f, args...; mask, enumerate)
        elseif !isempty(DataLayouts.each_slice_index(op, DataLayouts.first_indexable(args)))
            check_device_assumptions()
            kernel_subscope =
                serial isa Val{true} ? DataLayouts.ThisThread() :
                DataLayouts.slice_subscope(ThisKernel(), op, args...)
            subscope = slice_subscope_at_level(kernel_subscope, Val(L), op, f, args...)
            max_slices =
                length(DataLayouts.each_slice_index(op, DataLayouts.first_indexable(args)))
            check_index_count(max_slices)
            compact_args = Grids.toggle_compact_args(args...)
            parameter = slices_value(DataLayouts.slice_parameter, subscope, op, f, args...)
            launch_slice_loop(
                subscope,
                can_exceed_level(kernel_subscope, Val(L), op, f, args...),
                Val(R),
                op,
                DataLayouts.with_slice_parameter(f, Val(parameter)),
                mask,
                enumerate,
                compact_args,
                max_slices,
                default_max_waves(Val(W)),
            )
        end
    end
elseif HAS_VARIANTS
    @eval CCEXT register_cap(::Val{R}, _) where {R} = abs(Int(R))
    @eval CCEXT DataLayouts.with_register_cap(::ThisSubBlock{N, B}, ::Val{R}) where {N, B, R} =
        ThisSubBlock{N, B, R isa Integer && R > 0}()
    @eval CCEXT @inline function DataLayouts._foreach_slice(
        scope::ThisHost{L, R0}, op::O, f::F, mask, enumerate, serial, args...,
    ) where {L, R0, O, F}
        cap = Main.loop_cap(F)
        capt = Main.loop_capt(F)
        R =
            !isnothing(cap) ? cap :
            !isnothing(capt) ? (R0 isa Integer ? capt : -capt) : R0
        if !unrolled_all(Base.Fix1(has_inferred_slice_size, op), args)
            DataLayouts.unfused_slice_loop(scope, op, f, args...; mask, enumerate)
        elseif !isempty(DataLayouts.each_slice_index(op, DataLayouts.first_indexable(args)))
            check_device_assumptions()
            kernel_subscope =
                serial isa Val{true} ? DataLayouts.ThisThread() :
                DataLayouts.slice_subscope(ThisKernel(), op, args...)
            subscope = slice_subscope_at_level(kernel_subscope, Val(L), op, f, args...)
            max_slices =
                length(DataLayouts.each_slice_index(op, DataLayouts.first_indexable(args)))
            check_index_count(max_slices)
            compact_args = Grids.toggle_compact_args(args...)
            parameter = slices_value(DataLayouts.slice_parameter, subscope, op, f, args...)
            # launch_configuration reads MAX_WAVES when it is called (and caches by waves)
            waves = something(Main.loop_waves(F), Main.op_waves(op), Some(nothing))
            default_waves = MAX_WAVES[]
            isnothing(waves) || (MAX_WAVES[] = waves)
            try
                launch_slice_loop(
                    subscope,
                    can_exceed_level(kernel_subscope, Val(L), op, f, args...),
                    Val(R),
                    op,
                    DataLayouts.with_slice_parameter(f, Val(parameter)),
                    mask,
                    enumerate,
                    compact_args,
                    max_slices,
                )
            finally
                MAX_WAVES[] = default_waves
            end
        end
    end
end

# Compile-time census: every kernel compilation (lowering to PTX and assembly) is timed and
# logged with the current phase, the innermost ClimaAtmos caller of the launch, the kernel
# entry name, and its register cap, to COMPILE_OUT. CUDA 6 compiles in `compile_or_lookup`
# (cache hits take microseconds and are not logged), CUDA 5 in `compile`.
const CUDA_COMPILER = parentmodule(CUDA.cufunction)
const PTX_JOB = CUDA_COMPILER.GPUCompiler.CompilerJob{CUDA_COMPILER.GPUCompiler.PTXCompilerTarget}
const PHASE = Ref("setup")
const COMPILE_LOG = Tuple{String, String, String, String, Float64}[]
function log_compile(job, entry, seconds)
    seconds > 1e-3 || return
    st = stacktrace()
    i = findfirst(s -> occursin(r"ClimaAtmos_\w+/src/", string(s.file)), st)
    caller = isnothing(i) ? "" : string(st[i].func, " ", basename(string(st[i].file)), ":", st[i].line)
    push!(COMPILE_LOG, (PHASE[], caller, string(entry), string(job.config.target.maxregs), seconds))
end
if isdefined(CUDA_COMPILER, :compile_or_lookup)
    @eval CUDA_COMPILER @noinline function compile_or_lookup(job::Main.PTX_JOB)
        t0 = time_ns()
        result = invoke(compile_or_lookup, Tuple{CompilerJob}, job)
        Main.log_compile(job, result.entry, (time_ns() - t0) / 1e9)
        return result
    end
else
    @eval CUDA_COMPILER function compile(job::Main.PTX_JOB)
        t0 = time_ns()
        result = invoke(compile, Tuple{CompilerJob}, job)
        Main.log_compile(job, result.entry, (time_ns() - t0) / 1e9)
        return result
    end
end
function write_compile_log()
    open(get(ENV, "COMPILE_OUT", "compile.tsv"), "w") do io
        println(io, "phase\tcaller\tentry\tmaxregs\tseconds")
        for row in COMPILE_LOG
            println(io, join(row, '\t'))
        end
    end
    for phase in unique(first.(COMPILE_LOG))
        rows = filter(r -> r[1] == phase, COMPILE_LOG)
        @info "Kernel compilation" phase kernels = length(rows) seconds = sum(r -> r[5], rows; init = 0.0)
    end
end

variants = split(get(ENV, "VARIANTS", "base"), ';')
function set_variant!(v)
    isdefined(CA, :LOOP_MAXREGS) && empty!(CA.LOOP_MAXREGS)
    empty!(CAP_RULES)
    empty!(CAPT_RULES)
    empty!(WAVE_RULES)
    empty!(PAD_RULES)
    empty!(WAVE_OP_RULES)
    CCEXT.MAX_WAVES[] = DEFAULT_WAVES
    CUDA.limit!(L2_FETCH_LIMIT, DEFAULT_L2_FETCH)
    v == "base" && return
    for kv in split(v, ',')
        (k, n) = split(kv, '=')
        if k == "l2fetch"
            CUDA.limit!(L2_FETCH_LIMIT, parse(Int, n))
            @info "L2 fetch granularity" v CUDA.limit(L2_FETCH_LIMIT)
        elseif k == "waves"
            CCEXT.MAX_WAVES[] = parse(Int, n)
        elseif startswith(k, "cap:")
            push!(CAP_RULES, Regex(k[5:end]) => parse(Int, n))
        elseif startswith(k, "capt:")
            push!(CAPT_RULES, Regex(k[6:end]) => parse(Int, n))
        elseif startswith(k, "wavesop:")
            WAVE_OP_RULES[Symbol(k[9:end])] = parse(Int, n)
        elseif startswith(k, "waves:")
            push!(WAVE_RULES, Regex(k[7:end]) => parse(Int, n))
        elseif startswith(k, "pad:")
            push!(PAD_RULES, Regex(k[5:end]) => parse(Int, n))
        else
            CA.LOOP_MAXREGS[Symbol(k)] = parse(Int, n)
        end
    end
end

config_file = Input.parse_commandline(Input.argparse_settings())["config_file"]
cs = CoupledSimulation(config_file)
coupling_step! = getfield(parentmodule(run!), :step!)
for v in variants
    set_variant!(v)
    PHASE[] = v
    t = @elapsed (coupling_step!(cs); coupling_step!(cs); CUDA.synchronize())
    @info "Two coupling steps (with compilation)" v t
end
PHASE[] = "timing"
write_compile_log()

kname(n) = replace(replace(n, r"\(.*" => ""), r"_L\d+$" => "", r"_\d+$" => "")
time_ms = Dict{Tuple{String, String}, Float64}()   # (variant, kernel) => total ms
launches = Dict{Tuple{String, String}, Int}()
regs = Dict{Tuple{String, String}, String}()
fine_ms = Dict{Tuple{String, String}, Float64}()
fine_launches = Dict{Tuple{String, String}, Int}()
fine_shapes = Dict{Tuple{String, String}, Dict{NTuple{5, Int}, Int}}()
nsteps = Dict{String, Int}()
wall = Dict{String, Vector{Float64}}()
rounds = parse(Int, get(ENV, "ROUNDS", "3"))
steps = parse(Int, get(ENV, "STEPS", "3"))
for r in 1:rounds, v in variants
    set_variant!(v)
    res = CUDA.@profile external = false begin
        for _ in 1:steps
            t = @elapsed (coupling_step!(cs); CUDA.synchronize())
            push!(get!(wall, v, Float64[]), t)
        end
    end
    nsteps[v] = get(nsteps, v, 0) + steps
    d = res.device
    for i in eachindex(d.name)
        startswith(d.name[i], "[") && continue
        key = (v, kname(d.name[i]))
        time_ms[key] = get(time_ms, key, 0.0) + 1e3 * (d.stop[i] - d.start[i])
        launches[key] = get(launches, key, 0) + 1
        regs[key] = string(d.registers[i])
        # launch shape of each kernel name with its source line, per variant
        fine = (v, replace(d.name[i], r"\(.*" => ""))
        g, b = d.grid[i], d.block[i]
        shmem = d.shared_mem[i]
        shape = (
            ismissing(g) ? 0 : g.x * g.y * g.z,
            ismissing(b) ? 0 : b.x * b.y * b.z,
            ismissing(shmem) ? 0 : shmem.static + shmem.dynamic,
            ismissing(d.registers[i]) ? 0 : d.registers[i],
            ismissing(d.local_mem[i]) ? 0 : d.local_mem[i].thread,
        )
        fine_ms[fine] = get(fine_ms, fine, 0.0) + 1e3 * (d.stop[i] - d.start[i])
        fine_launches[fine] = get(fine_launches, fine, 0) + 1
        shapes = get!(fine_shapes, fine, Dict{NTuple{5, Int}, Int}())
        shapes[shape] = get(shapes, shape, 0) + 1
    end
end
set_variant!("base")

kernels = unique(last.(collect(keys(time_ms))))
total(v) = sum(get(time_ms, (v, k), 0.0) for k in kernels if !startswith(k, "rte_")) / nsteps[v]
println("device time per coupling step without the RRTMGP kernels, and median wall time per step:")
for v in variants
    w = sort(wall[v])
    println(rpad(v, 40), " ", round(total(v); digits = 2), " ms   wall ", round(1e3 * w[cld(end, 2)]; digits = 1), " ms")
end
base = first(variants)
top = sort(kernels; by = k -> -get(time_ms, (base, k), 0.0))[1:min(end, 40)]
println("\nms per coupling step (registers) of the 40 kernels with the most time in the first variant:")
println(join(["kernel"; variants], " | "))
for k in top
    cells = map(variants) do v
        t = get(time_ms, (v, k), 0.0) / nsteps[v]
        string(round(t; digits = 3), " (", get(regs, (v, k), ""), ")")
    end
    println(first(k, 90), " | ", join(cells, " | "))
end
open(get(ENV, "SHAPE_OUT", "shapes.tsv"), "w") do io
    println(io, "variant\tkernel\tms_per_step\tlaunches_per_step\tblocks\tthreads\tshmem\tregisters\tlocal_bytes\tshape_launches")
    for ((v, k), t) in fine_ms
        for (shape, n) in fine_shapes[(v, k)]
            println(io, v, '\t', k, '\t', t / nsteps[v], '\t', fine_launches[(v, k)] / nsteps[v], '\t', join(shape, '\t'), '\t', n)
        end
    end
end
open(get(ENV, "VARIANT_OUT", "variants.tsv"), "w") do io
    println(io, "variant\tkernel\tms_per_step\tlaunches_per_step\tregisters")
    for ((v, k), t) in time_ms
        println(io, v, '\t', k, '\t', t / nsteps[v], '\t', launches[(v, k)] / nsteps[v], '\t', regs[(v, k)])
    end
end

# With COUNTS_OUT set, record for every point of the explicit environment 1M microphysics whether its SGS
# quadrature exits early (-1 for a clear cell outside the mixed-phase band, -2 where no rates are possible)
# or how many quadrature states it evaluates, as the first tendency of one evaluation of that cache, and
# write the levels of every column on one line.
if haskey(ENV, "COUNTS_OUT")
    @eval CA @inline function _sum_1m_over_sgs(
        mode, scheme, sgs_quad, cmp, thp, ρ, T, w,
        q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
        λ_lagrange, α, ξ_liq, ξ_ice, dt, nsubs, λ, mu_S,
        β_precip, σ_S, S_star, λ_eq, args,
    )
        FT = typeof(ρ)
        code(c) = (; dq_lcl_dt = FT(c), dq_icl_dt = zero(FT), dq_rai_dt = zero(FT), dq_sno_dt = zero(FT))
        if isempty(args) && no_1m_condensate(q_lcl, q_icl, q_rai, q_sno) & !isfinite(FT(λ_eq))
            T_freeze = FT(TD.Parameters.T_freeze(thp)); T_icenuc = FT(TD.Parameters.T_icenuc(thp))
            ΔT_max = 8 * sqrt(max(FT(T′T′), zero(FT)))
            ((T - ΔT_max >= T_freeze) | (T + ΔT_max <= T_icenuc)) && return code(-1)
        end
        if isempty(args)
            T_hi = T + 8 * sqrt(max(FT(T′T′), zero(FT)))
            ϵ_precip = ifelse(β_precip > zero(FT), zero(FT), ϵ_numerics(FT))
            BMT.no_rates(scheme, cmp, thp, T_hi, q_lcl, q_icl, q_rai, q_sno, ϵ_precip) && return code(-2)
        end
        return _sum_over_conditional_sgs(
            (λ_scaled, α_scaled, shaft_frac) -> Microphysics1MEvaluator(
                mode, scheme, cmp, thp, ρ, w, q_rai, q_sno, λ, ξ_liq, ξ_ice, q_lcl, q_icl,
                λ_scaled, λ_eq, mu_S, α_scaled, β_precip, shaft_frac, dt, nsubs, args,
            ),
            thp, ρ, T, mu_S, σ_S, λ_lagrange, λ_eq, α, q_lcl + q_icl,
            T′T′, q′q′, corr_Tq, β_precip, S_star, sgs_quad,
        )
    end
    @eval CA function sum_over_conditional_nodes(
        eval::Microphysics1MEvaluator{<:BMT.LinearizedAverage},
        rule::ConditionalRule{N},
        spread::TemperatureSpread,
    ) where {N}
        FT = typeof(eval.ρ)
        n_states = 0
        @inbounds for k in 1:N
            nₖ = rule.nodes[k]
            nₖ.w <= zero(FT) && continue
            pts = _temperature_points(nₖ.T, spread)
            for j in 1:length(pts)
                (p, t) = pts[j]
                nₖ.w * p <= zero(FT) && continue
                n_states += 1
            end
        end
        return (; dq_lcl_dt = FT(n_states), dq_icl_dt = zero(FT), dq_rai_dt = zero(FT), dq_sno_dt = zero(FT))
    end
    atmos = cs.model_sims.atmos_sim.integrator
    (Y, p) = (atmos.u, atmos.p)
    CA.set_environment_microphysics_tendency_cache!(
        Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
    )
    counts = Array(parent(p.precomputed.ᶜmp_tendency⁰.dq_lcl_dt))
    nv = size(counts, 1)
    open(ENV["COUNTS_OUT"], "w") do io
        for c in CartesianIndices(size(counts)[2:end])
            println(io, join((Int(counts[v, Tuple(c)...]) for v in 1:nv), '\t'))
        end
    end
    @info "Quadrature counts" size(counts)
end

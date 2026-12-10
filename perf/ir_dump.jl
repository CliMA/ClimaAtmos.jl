# Temporary check (not for merging): compiles the point-loop microphysics kernel of perf/cm_grid.jl
# (variant grid_inline) under the register cap REDUCE_CAP, and saves what perf/ir_reduce.jl needs:
# the bitcode and options that CUDA.jl passes to the NVPTX back-end, the PTX and cubin that it makes
# from them, the arguments of its ptxas call, and the paths of the back-end library, ptxas and
# nvdisasm. It also checks that the kernel still gives wrong results under the cap.
#
# Usage: REDUCE_OUT=dir REDUCE_CAP=67 julia --project=.buildkite perf/ir_dump.jl <config args>
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx
import ClimaAtmos as CA
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import JSON

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const NVPTX = loaded(:NVPTX_LLVM_Backend_jll)
const ZLIB = loaded(:Zlib_jll)
const CUDACORE = loaded(:CUDACore)
const COMPILER = CUDACORE.CUDA_Compiler

const OUT = mkpath(ENV["REDUCE_OUT"])
const CAP = parse(Int, ENV["REDUCE_CAP"])

# Every bitcode module that reaches the NVPTX back-end, with the options of the call. CUDA.jl runs
# the compiler in the world age in which it was loaded, which does not see this method, so the
# script compiles the kernel again with GPUCompiler directly.
const DUMPS = Any[]
function GPUC.external_compile(backend::GPUC.ExternalBackend, input::Vector{UInt8},
        options::Base.RefValue{GPUC.NVPTXCompileOptions}, what::String; warn = msg -> @warn(msg))
    o = options[]
    push!(DUMPS, (; input = copy(input), cpu = unsafe_string(o.cpu), o.ptx_major, o.ptx_minor,
        o.is_64bit, o.opt_level, o.fma_contraction, o.verbose))
    return invoke(GPUC.external_compile, Tuple{GPUC.ExternalBackend, Vector{UInt8}, Ref, String},
        backend, input, options, what; warn)
end

# A ptxas wrapper that keeps the PTX, the cubin and the arguments of each call for the kernel.
const PTXAS = first(COMPILER.ptxas().exec)
wrapper = joinpath(mktempdir(), "ptxas")
write(wrapper, """
    #!/bin/bash
    input="\${@: -1}"
    output=""; previous=""
    for arg in "\$@"; do [ "\$previous" = "--output-file" ] && output="\$arg"; previous="\$arg"; done
    $PTXAS "\$@" || exit \$?
    if [ -n "\$output" ] && grep -q "mwe_" "\$input"; then
        n=\$(ls $OUT | grep -c '^ptxas_call_.*\\.ptx\$')
        cp "\$input" "$OUT/ptxas_call_\$n.ptx"
        cp "\$output" "$OUT/ptxas_call_\$n.cubin"
        printf '%s\\n' "\$@" > "$OUT/ptxas_call_\$n.args"
    fi
    exit 0
    """)
chmod(wrapper, 0o755)
@eval COMPILER ptxas() = $(`$wrapper`)

load(x::AbstractMatrix, i) = ntuple(k -> @inbounds(x[k, i]), Val(8))

@inline function tendencies((ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno), cmp, thp, dt, nsubs)
    q_lcl = max(0.0f0, q_lcl)
    q_icl = max(0.0f0, q_icl)
    q_rai = max(0.0f0, q_rai)
    q_sno = max(0.0f0, q_sno)
    q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
    return BMT.bulk_microphysics_tendencies(
        BMT.LinearizedAverage(), BMT.Microphysics1Moment(), cmp, thp,
        ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
    )
end

function mwe_grid!(out, x, cmp, thp, dt, nsubs)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        r = tendencies(load(x, i), cmp, thp, dt, nsubs)
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
        i += stride
    end
    return
end

# The extreme inputs of perf/cm_grid.jl: every condensate is drawn log-uniformly from 1e-38 to 1e-2,
# or zero, so that divisions often take the slow path.
function inputs(n)
    x = Array{Float32}(undef, 8, n)
    for j in 1:n
        h = (j * 0.6180339887) % 1
        lat, long, z = 180 * h - 90, Float32(j % 360), Float32(40000 * ((j * 0.7548776662) % 1))
        T = max(200.0f0, 300 - 0.0065f0 * z)
        ρ = 1.2f0 * exp(-z / 8000)
        w = 2 * sind(long) * cosd(lat)
        q = ntuple(k -> (j + k) % 9 == 0 ? 0.0f0 : 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1)), 4)
        q_tot = max(1.0f-5, 0.02f0 * exp(-z / 2500)) + sum(q)
        x[:, j] .= (ρ, T, w, q_tot, q...)
    end
    return CuArray(x)
end

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)
params = CA.ClimaAtmosParameters(config)
args = (CA.Parameters.microphysics_1m_params(params), CA.Parameters.thermodynamics_params(params),
    10.0f0, config.parsed_args["microphysics_n_substeps"])
x = inputs(2^20)
out = CUDA.zeros(Float32, 4, 2^20)

function results(maxregs)
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_grid" mwe_grid!(out, x, args...)
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    values = map(1:3) do _
        fill!(out, 0)
        kernel(out, x, args...; threads, blocks)
        Array(out)
    end
    return values, CUDA.registers(kernel)
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

(capped, regs) = results(CAP)
tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), (out, x, args...))...}
job = GPUC.CompilerJob(GPUC.methodinstance(typeof(mwe_grid!), tt),
    CUDACORE.compiler_config(CUDA.device(); maxregs = CAP, name = "mwe_grid"))
asm = GPUC.JuliaContext() do ctx
    first(GPUC.compile(:asm, job))
end
dump = only(filter(d -> occursin("mwe_grid", String(copy(d.input))), DUMPS))
write(joinpath(OUT, "kernel.bc"), dump.input)
(reference, natural) = results(nothing)
println(CUDA.name(CUDA.device()), ": $natural registers without a cap and $regs under cap $CAP; ",
    "results under the cap differ from the uncapped ones at ",
    join(map(r -> ndiff(r, reference[1]), capped), ' '), " of $(length(reference[1])) values")

ptx = read(joinpath(OUT, "ptxas_call_0.ptx"), String)
flags = filter(a -> !(a == "--output-file" || endswith(a, ".cubin") || endswith(a, ".ptx")),
    readlines(joinpath(OUT, "ptxas_call_0.args")))
open(joinpath(OUT, "config.json"), "w") do io
    write(io, JSON.json(Dict(
        "libnvptx" => NVPTX.libnvptx, "libz" => ZLIB.libz,
        "julia_libdir" => joinpath(Sys.BINDIR, Base.PRIVATE_LIBDIR),
        "ptxas" => PTXAS, "nvdisasm" => joinpath(dirname(PTXAS), "nvdisasm"),
        "cpu" => dump.cpu, "ptx_major" => dump.ptx_major, "ptx_minor" => dump.ptx_minor,
        "is_64bit" => dump.is_64bit, "opt_level" => dump.opt_level,
        "fma_contraction" => dump.fma_contraction, "verbose" => dump.verbose,
        "version_line" => match(r"\.version \S+", ptx).match,
        "target_line" => match(r"\.target \S+", ptx).match,
        "ptxas_flags" => flags, "kernel" => "mwe_", "cap" => CAP,
        "threads" => 4, "window" => 24, "min_cap" => 24,
        "checkpoint" => abspath(joinpath(OUT, "best.bc")), "log" => abspath(joinpath(OUT, "progress.log")),
    )))
end
println(read(joinpath(OUT, "config.json"), String))

# The test of perf/ir_reduce.jl on this module, and its PTX against CUDA.jl's.
test = joinpath(@__DIR__, "ir_interesting.py")
(config, kernel) = (joinpath(OUT, "config.json"), joinpath(OUT, "kernel.bc"))
run(`python3 $test --explain $config $kernel $(joinpath(OUT, "check"))`)
status = run(ignorestatus(`python3 $test $config $kernel`)).exitcode
log = joinpath(OUT, "progress.log")
println("the test returns $status; ", isfile(log) ? read(log, String) : "no log")
normalize(ptx) = split(replace(ptx, r"\.maxnreg \d+[^\n]*" => ".maxnreg", r"//[^\n]*" => ""), '\n')
(ours, theirs) = map(f -> normalize(read(f, String)), (joinpath(OUT, "check", "module.ptx"), joinpath(OUT, "ptxas_call_0.ptx")))
println("PTX through ctypes: $(length(ours)) lines; CUDA.jl's: $(length(theirs)) lines; ",
    count(i -> ours[i] != theirs[i], 1:min(length(ours), length(theirs))), " lines differ; ",
    "the direct compile's PTX ", normalize(asm) == theirs ? "matches" : "differs from", " CUDA.jl's")

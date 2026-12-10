# Temporary check (not for merging): reduces the bitcode that perf/ir_dump.jl saved with llvm-reduce,
# using perf/ir_interesting.py as the test, and compiles the reduced module under every cap of the
# test's window. llvm-reduce comes from the LLVM_full_jll release closest to the LLVM 23.1.2 of
# NVPTX_LLVM_Backend_jll, so that the bitcode it writes is read by the same LLVM release.
#
# Usage: REDUCE_IN=dir REDUCE_OUT=dir REDUCE_TIMEOUT=240m REDUCE_JOBS=8 julia perf/ir_reduce.jl
using Pkg
Pkg.activate(; temp = true)
Pkg.add(name = "LLVM_full_jll", version = "23.1.4")
import LLVM_full_jll

const IN = ENV["REDUCE_IN"]
const OUT = mkpath(ENV["REDUCE_OUT"])
const PYTHON = Sys.which("python3")
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const TOOLS = joinpath(LLVM_full_jll.artifact_dir, "tools")
tool(name) = joinpath(TOOLS, name)
println("LLVM_full_jll tools: ", join(readdir(TOOLS), ' '))
foreach(name -> isfile(tool(name)) || error("LLVM_full_jll has no $name"), ("llvm-reduce", "llvm-as", "llvm-dis"))

const CHECKPOINT = abspath(joinpath(OUT, "best.bc"))
const LOG = touch(abspath(joinpath(OUT, "progress.log")))
const CONFIG = joinpath(OUT, "config.json")
settings = """{"threads": 4, "window": 24, "min_cap": 24, "checkpoint": "$CHECKPOINT", "log": "$LOG"}"""
run(`$PYTHON -c "import json, sys; c = json.load(open(sys.argv[1])); c.update(json.loads(sys.argv[2])); json.dump(c, open(sys.argv[3], 'w'), indent=1)" $(joinpath(IN, "config.json")) $settings $CONFIG`)

withenv("LD_LIBRARY_PATH" => join([LLVM_full_jll.LIBPATH[], get(ENV, "LD_LIBRARY_PATH", "")], ':')) do
    println("\n--- llvm-reduce")
    done = Ref(false)
    progress = @async while !done[]
        sleep(300)
        lines = readlines(LOG)
        isempty(lines) || println("    $(length(lines)) modules keep the hazard; latest: ", last(lines))
        flush(stdout)
    end
    reduced = joinpath(OUT, "reduced.ll")
    seconds = @elapsed run(ignorestatus(`timeout $(ENV["REDUCE_TIMEOUT"]) $(tool("llvm-reduce"))
        --write-tmp-files-as-bitcode --test=$PYTHON --test-arg=$TEST --test-arg=$CONFIG
        -j $(ENV["REDUCE_JOBS"]) -o $reduced $(joinpath(IN, "kernel.bc"))`))
    done[] = true
    println("llvm-reduce ran for $(round(seconds / 60; digits = 1)) minutes; ",
        length(readlines(LOG)), " modules kept the hazard")
    if !isfile(reduced)
        println("llvm-reduce did not finish; the smallest module that kept the hazard follows")
        run(`$(tool("llvm-dis")) $CHECKPOINT -o $reduced`)
    end
    run(`$(tool("llvm-as")) $reduced -o $(joinpath(OUT, "reduced.bc"))`)

    println("\n--- the reduced module")
    run(`$PYTHON $TEST --explain $CONFIG $(joinpath(OUT, "reduced.bc")) $(joinpath(OUT, "reduced"))`)
    println("\n", read(reduced, String))
    println("\n--- its PTX")
    println(read(joinpath(OUT, "reduced", "module.ptx"), String))
end

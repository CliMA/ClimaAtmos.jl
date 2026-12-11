# A ptxas miscompilation on sm_60 (P100) under register caps
#
# On compute capability 6.0, ptxas compiles a Float32 division to a fast path and a call of a shared
# slow path, which runs when the operands are too small or too large for the fast path. When a
# register cap leaves the slow path too few free registers, it saves caller registers to local
# memory and loads them back before it returns, without waiting for those loads to complete. The
# caller then reads one of these registers before its load completes, and gets the value that the
# slow path left in it, or writes one of them, and the late load overwrites the new value.
#
# Each thread of this kernel takes the points i, i + stride, ..., and advances cloud liquid and cloud
# ice at each point over three implicit steps, in which cloud liquid turns into rain and cloud ice
# melts. The script runs the kernel without a register cap and under each cap from 16 to 40, three
# times each, and counts the results that differ from the uncapped ones.
using CUDA

function kernel!(out, x)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    @inbounds while i <= size(out, 2)
        T = 280.0f0
        q = max.((x[1, i], x[2, i]), 0.0f0)
        for _ in 1:3
            D_a = log1p(exp(1000.0f0 * q[1])) * 1.0f-7 / q[1]
            D_m = max(T - 273.0f0, 0.0f0) * 1.0f-6 / q[2]
            dq = (q[1] / (1 + D_a), q[2] / (1 + D_m)) .- q
            q = q .+ dq
            T += 3.0f6 * dq[2] / 1000.0f0
        end
        out[1, i], out[2, i] = q
        i += stride
    end
end

# Condensates drawn log-uniformly from 1e-38 to 1e-2, so that many divisions take their slow path.
x = CuArray(10.0f0 .^ (-2 .- 36 .* rand(Float32, 2, 2^20)))
out = similar(x)

function results(maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs kernel!(out, x)
    runs = [(kernel(out, x; threads = 256, blocks = 1024); Array(out)) for _ in 1:3]
    return runs, CUDA.registers(kernel)
end

(reference, registers) = results(nothing, out, x)
println(CUDA.name(device()), ", no cap: $registers registers, reruns differ at ",
    [count(r .!== reference[1]) for r in reference[2:3]], " of $(length(out)) values")
for cap in 16:40
    (runs, nregs) = results(cap, out, x)
    println("cap $cap: $nregs registers, results differ at ", [count(r .!== reference[1]) for r in runs],
        " of $(length(out)) values")
end

# A ptxas miscompilation on sm_60 (P100) under register caps
#
# On compute capability 6.0, ptxas compiles a Float32 division to a fast path and a call of a shared
# slow path, which runs when the operands are too small or too large for the fast path. When a
# register cap leaves the slow path too few free registers, it saves caller registers to local
# memory and loads them back before it returns, without waiting for those loads to complete. The
# caller then reads one of these registers before its load completes, and gets the value that the
# slow path left in it.
#
# Each thread of this kernel takes the points i, i + stride, ..., and advances three condensates of
# each point (cloud liquid, cloud ice and rain) over three implicit substeps, in which cloud liquid
# turns into rain and cloud ice melts above freezing, and the temperature changes with the latent
# heat. Many condensates are tiny, so many divisions take their slow path, and a zero condensate
# gives a NaN tendency, in every run. The script runs the kernel without a register cap and under
# each cap from 16 to 40, three times each, and counts the results that differ from the uncapped
# ones.
using CUDA

# The rate at which cloud liquid q turns into rain, with a smooth threshold at q = 3.75e-4.
@inline function autoconversion(q)
    k = 10.0f0 * (q / 0.000375f0 - 1 + 4.540096f-6)
    return (log1p(exp(k)) / 10.0f0 - 4.540096f-6) * 0.000375f0 / 3000.0f0
end

# The temperature change from the latent heat of the condensate changes Δ.
@inline heating(Δ) = (2.5008f6 * (Δ[1] + Δ[3]) + 2.8344f6 * Δ[2]) / 1004.5f0

# The tendencies of one backward Euler step over Δt.
@inline function tendencies(T, q, Δt)
    D_a = autoconversion(q[1]) / q[1]
    D_m = ifelse(T > 273.15f0, (T - 273.15f0) * 1.0f-6, 0.0f0) / q[2]
    q_lcl = q[1] / (1 + D_a * Δt)
    q_icl = q[2] / (1 + D_m * Δt)
    g = 1.0f0 / Δt
    return map(d -> d * g, (q_lcl - q[1], q_icl - q[2], D_a * Δt * q_lcl))
end

@inline function substeps(T, q, Δt, nsub)
    q = map(x -> max(x, 0.0f0), q)
    Δt_sub = Δt / nsub
    for _ in 1:nsub
        q = map(x -> max(x, 0.0f0), q)
        dq_dt = tendencies(T, q, Δt_sub)
        q = map((x, d) -> x + d * Δt_sub, q, dq_dt)
        T += heating(dq_dt) * Δt_sub
    end
    return q
end

# The temperature and the condensates of point i (a function, so that the loop index is not
# captured by a closure).
@inline load(x, i) = ntuple(k -> @inbounds(x[k, i]), Val(4))

function kernel!(out, x, Δt, nsub)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        (T, q_lcl, q_icl, q_rai) = load(x, i)
        q = substeps(T, (q_lcl, q_icl, q_rai), Δt, nsub)
        @inbounds out[1, i] = q[1]
        @inbounds out[2, i] = q[2]
        @inbounds out[3, i] = q[3]
        i += stride
    end
    return
end

# Inputs: the temperature from 200 to 300 K, and the condensates, each drawn log-uniformly from 1e-38
# to 1e-2, or zero.
function inputs(n)
    x = zeros(Float32, 4, n)
    for j in 1:n
        x[1, j] = 200.0f0 + 100.0f0 * Float32((j * 0.7548776662) % 1)
        for k in 1:3
            x[1 + k, j] = (j + k) % 9 == 0 ? 0.0f0 : 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1))
        end
    end
    return CuArray(x)
end

function results(maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs kernel!(out, x, 10.0f0, 3)
    (; threads, blocks) = launch_configuration(kernel.fun)
    values = map(1:3) do _
        fill!(out, 0)
        kernel(out, x, 10.0f0, 3; threads, blocks)
        Array(out)
    end
    return values, CUDA.registers(kernel)
end

(x, out) = (inputs(2^20), CUDA.zeros(Float32, 3, 2^20))
println(CUDA.name(device()), ", compute capability ", capability(device()))
(reference, registers) = results(nothing, out, x)
println("no cap: $registers registers; reruns differ at ",
    join(map(v -> count(i -> v[i] !== reference[1][i], eachindex(v)), reference[2:3]), ", "), " values")
for cap in 16:40
    (values, registers) = results(cap, out, x)
    println("cap $cap: $registers registers, results differ from the uncapped ones at ",
        join(map(v -> count(i -> v[i] !== reference[1][i], eachindex(v)), values), ", "), " of ",
        length(reference[1]), " values")
end

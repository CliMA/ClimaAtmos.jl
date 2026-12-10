# A ptxas miscompilation on sm_60 (P100) under register caps
#
# On compute capability 6.0, ptxas compiles a Float32 division to a fast path and a call of a shared
# slow path, which runs when the operands are too small or too large for the fast path. When a
# register cap leaves the slow path too few free registers, it saves caller registers to local
# memory and loads them back before it returns, without waiting for those loads to complete. The
# caller then reads one of these registers before its load completes, and gets the value that the
# slow path left in it.
#
# Each thread of this kernel takes the points i, i + stride, ..., and evaluates three substeps of a
# small implicit microphysics update for each point: rain forms from cloud liquid at a rate with a
# smooth threshold, and cloud ice melts above freezing. The inputs make many divisions take their
# slow path. Under register caps in the 20s, the results differ from the uncapped ones.
using CUDA

@inline function autoconversion(q)
    x = max(max(0.0f0, q), 2.2737368f-13)
    kt = 10.0f0 * (x / 0.000375f0 - 1 + 4.540096f-6)
    return (log1p(exp(kt)) / 10.0f0 - 4.540096f-6) * 0.000375f0 / 3000.0f0
end

@inline heating(Δ) = (2.5008f6 * (Δ[1] + Δ[3]) + 2.8344f6 * (Δ[2] + Δ[4])) / 1004.5f0

# One backward Euler step of the species q = (cloud liquid, cloud ice, rain, snow) over Δt.
@inline function step(ρ, T, q, Δt)
    D_a = autoconversion(q[1]) / max(1.0f-10, q[1])
    S_melt = ifelse((q[2] > 1.0f-13) & (T > 273.15f0), (T - 273.15f0) * 1.0f-6 / ρ, 0.0f0)
    D_m = S_melt / max(1.0f-10, q[2])
    invΔt = 1.0f0 / Δt
    b = map(x -> 0.0f0 + invΔt * x, q)
    x1 = b[1] / (invΔt - (0.0f0 - D_a))
    x2 = b[2] / (invΔt - (0.0f0 - D_m))
    y1 = muladd(0.0f0 + D_a, x1, muladd(0.0f0, x2, b[3])) / invΔt
    y2 = muladd(0.0f0, x1, muladd(0.0f0, x2, b[4])) / invΔt
    Δ = (x1 - q[1], x2 - q[2], y1 - q[3], y2 - q[4])
    ΔT = heating(Δ)
    ΔT_max = 0.033333335f0 * Δt
    g = ifelse(abs(ΔT) > ΔT_max, ΔT_max / max(abs(ΔT), eps(Float32)), 1.0f0) / Δt
    return map(d -> d * g, Δ)
end

@inline function rain(ρ, T, q, Δt, nsub)
    q = map(x -> max(x, 0.0f0), q)
    Δt_sub = Δt / Float32(nsub)
    for _ in 1:nsub
        q = map(x -> max(x, 0.0f0), q)
        dq_dt = step(ρ, T, q, Δt_sub)
        q = map((x, d) -> x + d * Δt_sub, q, dq_dt)
        T += heating(dq_dt) * Δt_sub
    end
    return q[3]
end

@inline load(x, i, ::Val{N}) where {N} = ntuple(k -> @inbounds(x[k, i]), Val(N))

function kernel!(out, x, Δt, nsub)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = load(x, i, Val(8))
        @inbounds out[3, i] = rain(ρ, T, (q_lcl, q_icl, q_rai, q_sno), Δt, nsub)
        i += stride
    end
    return
end

# Inputs: the density, the temperature, two values that the kernel does not use, and four
# condensates, each drawn log-uniformly from 1e-38 to 1e-2, or zero.
function inputs(n)
    x = zeros(Float32, 8, n)
    for j in 1:n
        x[1, j] = 0.1f0 + 1.1f0 * Float32((j * 0.6180339887) % 1)
        x[2, j] = 200.0f0 + 100.0f0 * Float32((j * 0.7548776662) % 1)
        for k in 1:4
            x[4 + k, j] = (j + k) % 9 == 0 ? 0.0f0 : 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1))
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

(x, out) = (inputs(2^20), CUDA.zeros(Float32, 4, 2^20))
println(CUDA.name(device()), ", compute capability ", capability(device()))
(reference, registers) = results(nothing, out, x)
println("no cap: $registers registers")
for cap in 16:40
    (values, registers) = results(cap, out, x)
    println("cap $cap: $registers registers, results differ from the uncapped ones at ",
        join(map(v -> count(i -> v[i] !== reference[1][i], eachindex(v)), values), ", "), " values")
end

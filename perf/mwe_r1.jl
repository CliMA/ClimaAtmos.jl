using CUDA

@inline function substeps(T, q, Δt, nsub)
    q = max.(q, 0.0f0)
    Δt_sub = Δt / nsub
    for _ in 1:nsub
        q = max.(q, 0.0f0)
        k = 10.0f0 * (q[1] / 0.000375f0 - 1 + 4.540096f-6)
        D_a = (log1p(exp(k)) / 10.0f0 - 4.540096f-6) * 0.000375f0 / 3000.0f0 / q[1]
        D_m = ifelse(T > 273.15f0, (T - 273.15f0) * 1.0f-6, 0.0f0) / q[2]
        q_lcl = q[1] / (1 + D_a * Δt_sub)
        q_icl = q[2] / (1 + D_m * Δt_sub)
        dq_dt = (q_lcl - q[1], q_icl - q[2], D_a * Δt_sub * q_lcl) .* (1.0f0 / Δt_sub)
        q = q .+ dq_dt .* Δt_sub
        T += (2.5008f6 * (dq_dt[1] + dq_dt[3]) + 2.8344f6 * dq_dt[2]) / 1004.5f0 * Δt_sub
    end
    return q
end

function kernel!(out, x, Δt, nsub)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        @inbounds q = substeps(x[1, i], (x[2, i], x[3, i], x[4, i]), Δt, nsub)
        @inbounds out[1, i] = q[1]
        @inbounds out[2, i] = q[2]
        @inbounds out[3, i] = q[3]
        i += stride
    end
    return
end

function inputs(n)
    x = zeros(Float32, 4, n)
    for j in 1:n
        x[1, j] = 200.0f0 + 100.0f0 * Float32((j * 0.7548776662) % 1)
        for k in 1:3
            x[1 + k, j] = 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1))
        end
    end
    return CuArray(x)
end

function results(maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs kernel!(out, x, 10.0f0, 3)
    (; threads, blocks) = launch_configuration(kernel.fun)
    runs = map(1:3) do _
        fill!(out, 0)
        kernel(out, x, 10.0f0, 3; threads, blocks)
        Array(out)
    end
    return runs, CUDA.registers(kernel)
end

(x, out) = (inputs(2^20), CUDA.zeros(Float32, 3, 2^20))
(reference, registers) = results(nothing, out, x)
println(CUDA.name(device()), ", no cap: $registers registers, reruns differ at ",
    [count(r .!== reference[1]) for r in reference[2:3]], " of $(length(out)) values")
for cap in 16:40
    (runs, nregs) = results(cap, out, x)
    println("cap $cap: $nregs registers, results differ at ", [count(r .!== reference[1]) for r in runs],
        " of $(length(out)) values")
end

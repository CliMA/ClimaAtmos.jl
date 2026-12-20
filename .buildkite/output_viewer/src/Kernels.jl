"""
    Kernels

Reduce flat `Vector{Float32}` arrays in column-major order, given with their sizes.

`site/js/kernels.js` has JavaScript versions of `nanstats` and `diffstats`, which the page
uses.
"""
module Kernels

"""
    horizontal_mean!(out, a, nx, ny, w; nused = nx)

Write to `out` the mean of `a` over its first two dimensions, with weights `w`.

The weights `w` apply along the second dimension, and only the first `nused` of the `nx`
entries of the first dimension enter the mean.

`a` holds `nx * ny * length(out)` values in column-major order and `w` holds `ny` weights,
such as the cosine of latitude.
NaN values are left out of the sum and of the weight, and an entry whose values are all NaN
is NaN.
"""
function horizontal_mean!(
    out::Vector{Float32},
    a::Vector{Float32},
    nx::Int,
    ny::Int,
    w::Vector{Float32};
    nused::Int = nx,
)
    m = length(out)
    length(a) == nx * ny * m ||
        throw(DimensionMismatch("a must hold nx * ny * length(out) values"))
    length(w) == ny || throw(DimensionMismatch("w must hold ny values"))
    for k in 1:m
        s = 0.0
        sw = 0.0
        base = (k - 1) * nx * ny
        for j in 1:ny
            wj = Float64(w[j])
            for i in 1:nused
                x = a[base + (j - 1) * nx + i]
                if !isnan(x)
                    s += wj * x
                    sw += wj
                end
            end
        end
        out[k] = sw > 0 ? Float32(s / sw) : NaN32
    end
    return out
end

"""
    first_dim_mean!(out, a, n; nused = n)

Write to `out` the unweighted mean of `a` over the first `nused` indices of its first
dimension.

The first dimension has length `n`.

`a` holds `n * length(out)` values in column-major order.
NaN values are left out, and an entry whose values are all NaN is NaN.
On a longitude-latitude grid, the result is the zonal mean.
"""
function first_dim_mean!(out::Vector{Float32}, a::Vector{Float32}, n::Int; nused::Int = n)
    m = length(out)
    length(a) == n * m || throw(DimensionMismatch("a must hold n * length(out) values"))
    for k in 1:m
        s = 0.0
        c = 0
        base = (k - 1) * n
        for i in 1:nused
            x = a[base + i]
            if !isnan(x)
                s += x
                c += 1
            end
        end
        out[k] = c > 0 ? Float32(s / c) : NaN32
    end
    return out
end

"""
    nanstats(a)

Return `(min, max, mean, count)` over the finite values of `a`.

The first three are NaN when `a` has no finite value.
"""
function nanstats(a::AbstractArray{Float32})
    lo = Inf
    hi = -Inf
    s = 0.0
    c = 0
    for x in a
        if isfinite(x)
            lo = min(lo, Float64(x))
            hi = max(hi, Float64(x))
            s += x
            c += 1
        end
    end
    c == 0 && return (NaN, NaN, NaN, 0)
    return (lo, hi, s / c, c)
end

"""
    diffstats(a, b)

Return `(maxabs, rms, scale, count)` of the difference `a - b` where both are finite.

`maxabs` is the largest absolute difference, `rms` the root mean square difference, `scale`
the largest absolute value of `b`, and `count` the number of entries compared.
"""
function diffstats(a::AbstractArray{Float32}, b::AbstractArray{Float32})
    length(a) == length(b) || throw(DimensionMismatch("a and b must have the same length"))
    maxabs = 0.0
    ss = 0.0
    scale = 0.0
    c = 0
    for i in eachindex(a, b)
        x = a[i]
        y = b[i]
        if isfinite(x) && isfinite(y)
            d = abs(Float64(x) - Float64(y))
            maxabs = max(maxabs, d)
            ss += d * d
            scale = max(scale, abs(Float64(y)))
            c += 1
        end
    end
    c == 0 && return (NaN, NaN, NaN, 0)
    return (maxabs, sqrt(ss / c), scale, c)
end

end

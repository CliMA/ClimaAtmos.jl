"""
    Blob

Write many arrays into one binary file, with a JSON reference for each.

An array is written as little-endian `Float32` or `Float64` values in column-major order, at an
offset that is a multiple of 8, so that the page can view it as a typed array without a copy.
`Reduce` writes the arrays of one variable one after another, so that the page can fetch a
variable with one HTTP range request.
"""
module Blob

ENDIAN_BOM == 0x04030201 || error("the blob format assumes a little-endian host")

"""
    BlobWriter()

Create an empty blob in memory.
"""
struct BlobWriter
    io::IOBuffer
end

BlobWriter() = BlobWriter(IOBuffer())

dtype(::Type{Float32}) = "f32"
dtype(::Type{Float64}) = "f64"

"""
    offset(w)

Pad the blob `w` to a multiple of 8 bytes, and return its length.
"""
function offset(w::BlobWriter)
    write(w.io, zeros(UInt8, (-position(w.io)) & 7))
    return position(w.io)
end

"""
    put!(w, a)

Write the array `a` to the blob `w`, and return its reference.

The reference has `offset` in bytes, `length` in values of `dtype`, and `shape`, the size of `a`
in Julia (column-major) order.
"""
function put!(w::BlobWriter, a::AbstractArray{T}) where {T <: Union{Float32, Float64}}
    start = offset(w)
    write(w.io, collect(vec(a)))
    return Dict{String, Any}(
        "offset" => start,
        "length" => length(a),
        "dtype" => dtype(T),
        "shape" => collect(size(a)),
    )
end

"""
    put_raw!(w, raw, ref)

Write the bytes `raw` of the array that `ref` describes, and return `ref` with its offset.
"""
function put_raw!(w::BlobWriter, raw::AbstractVector{UInt8}, ref)
    start = offset(w)
    write(w.io, raw)
    return merge(ref, Dict{String, Any}("offset" => start))
end

"""
    bytes(w)

Return the bytes written to the blob `w` so far, and leave `w` unchanged.
"""
bytes(w::BlobWriter) = take!(copy(w.io))

end

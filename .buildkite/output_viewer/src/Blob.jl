"""
    Blob

Write many arrays into one binary file, with a JSON reference for each, and read them back.

An array is stored as little-endian `Float32` or `Float64` values in column-major order, at
an offset that is a multiple of 8.
An array of `MIN_COMPRESSED` bytes or more is compressed where that makes it smaller: its
bytes are shuffled, the first byte of every value first, and then deflated in the zlib
format, which the page inflates with the `DecompressionStream` of the browser.
An array can be stored in chunks, one for each index of its last dimension, so that the page
can fetch one of them.
`Reduce` writes the arrays of one variable one after another, so that the page can fetch a
variable with one HTTP range request.
"""
module Blob

import CodecZlib

ENDIAN_BOM == 0x04030201 || error("the blob format assumes a little-endian host")

"""
The size in bytes from which an array is compressed; a smaller one is stored as it is.
"""
const MIN_COMPRESSED = 4096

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
eltype_of(ref) = ref["dtype"] == "f64" ? Float64 : Float32

"""
    position(w)

Return the number of bytes written to the blob `w`.
"""
Base.position(w::BlobWriter) = position(w.io)

"""
    align!(w)

Pad the blob `w` to a multiple of 8 bytes, and return its length.
"""
function align!(w::BlobWriter)
    write(w.io, zeros(UInt8, (-position(w)) & 7))
    return position(w)
end

"""
    shuffle(raw, k)

Return the bytes `raw` of values of `k` bytes each, ordered by their place in a value.
"""
shuffle(raw, k) = vec(permutedims(reshape(raw, k, :)))

"""
    unshuffle(raw, k)

Return the bytes `raw` that `shuffle` ordered, back in the order of the values.
"""
unshuffle(raw, k) = vec(permutedims(reshape(raw, :, k)))

"""
    put!(w, a; chunked = false)

Write the array `a` to the blob `w`, and return its reference.

The array is compressed where that makes it smaller.
The reference has `offset` in bytes, `length` in values of `dtype`, and `shape`, the size of
`a` in Julia (column-major) order.
A compressed array also has `codec`, "shuffle-deflate", and `bytes`, its size in the blob.
With `chunked`, each slice of `a` along its last dimension is stored and compressed on its
own, one after another, and `chunks` holds the offset and the size in bytes of each.
"""
function put!(
    w::BlobWriter,
    a::AbstractArray{T};
    chunked = false,
) where {T <: Union{Float32, Float64}}
    flat = vec(a isa Array ? a : collect(a))
    ref = Dict{String, Any}(
        "length" => length(a),
        "dtype" => dtype(T),
        "shape" => collect(size(a)),
    )
    m = chunked ? size(a, ndims(a)) : 1
    n = m == 0 ? 0 : length(flat) ÷ m
    parts = [view(flat, ((k - 1) * n + 1):(k * n)) for k in 1:m]
    stored = parts
    if sizeof(flat) >= MIN_COMPRESSED
        packed = [
            CodecZlib.transcode(
                CodecZlib.ZlibCompressor,
                shuffle(reinterpret(UInt8, p), sizeof(T)),
            ) for p in parts
        ]
        if sum(length, packed) < sizeof(flat)
            stored = packed
            ref["codec"] = "shuffle-deflate"
        end
    end
    ref["offset"] = align!(w)
    chunks = map(stored) do part
        start = position(w)
        write(w.io, part)
        return [start, position(w) - start]
    end
    haskey(ref, "codec") && (ref["bytes"] = position(w) - ref["offset"])
    chunked && (ref["chunks"] = chunks)
    return ref
end

"""
    put_raw!(w, raw, ref)

Write the stored bytes `raw` of the array that `ref` describes, and return `ref` at its new
place.
"""
function put_raw!(w::BlobWriter, raw::AbstractVector{UInt8}, ref)
    start = align!(w)
    write(w.io, raw)
    moved = merge(ref, Dict{String, Any}("offset" => start))
    if haskey(ref, "chunks")
        moved["chunks"] = [[c[1] - ref["offset"] + start, c[2]] for c in ref["chunks"]]
    end
    return moved
end

"""
    bytes(w)

Return the bytes written to the blob `w` so far, and leave `w` unchanged.
"""
bytes(w::BlobWriter) = take!(copy(w.io))

"""
    stored_bytes(ref)

Return the size in the blob of the array that `ref` describes, compressed or not.
"""
stored_bytes(ref) = get(ref, "bytes", ref["length"] * sizeof(eltype_of(ref)))

"""
    bytes_of(blob, ref)

Return a view of the stored bytes of the array that `ref` describes in `blob`.
"""
bytes_of(blob, ref) = view(blob, (ref["offset"] + 1):(ref["offset"] + stored_bytes(ref)))

"""
    read_array(blob, ref)

Return the values of the array that `ref` describes in `blob`, as a vector of their stored
type.
"""
function read_array(blob, ref)
    T = eltype_of(ref)
    codec = get(ref, "codec", nothing)
    codec === nothing &&
        return Vector{T}(reinterpret(T, Vector{UInt8}(bytes_of(blob, ref))))
    codec == "shuffle-deflate" || error("unknown codec $codec")
    raw = UInt8[]
    for (offset, bytes) in get(ref, "chunks", [[ref["offset"], ref["bytes"]]])
        packed = blob[(offset + 1):(offset + bytes)]
        append!(
            raw,
            unshuffle(CodecZlib.transcode(CodecZlib.ZlibDecompressor, packed), sizeof(T)),
        )
    end
    return Vector{T}(reinterpret(T, raw))
end

end

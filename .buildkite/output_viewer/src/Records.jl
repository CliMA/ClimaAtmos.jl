"""
    Records

Values that the packer writes into its JSON documents and its notes.
"""
module Records

"""
    finite(x)

Return `x` where it is a finite number, and `nothing`, which JSON writes as null, otherwise.
"""
finite(x) = x !== nothing && isfinite(x) ? x : nothing

"""
    errortext(e, path = nothing)

Return the first line of the message of exception `e`, cut to 200 characters.

If `path` is given, replace it in the message with its file name.
"""
function errortext(e, path = nothing)
    line = first(split(sprint(showerror, e), '\n'))
    path === nothing || (line = replace(line, path => basename(path)))
    return length(line) > 200 ? first(line, 200) * "…" : line
end

"""
    size_text(bytes)

Return the size of a file of `bytes` bytes as Buildkite writes it, such as `566 KB`.

A kilobyte is 1024 bytes, and the number has three significant digits, rounded half up.
"""
function size_text(bytes::Integer)
    bytes < 1024 && return bytes == 1 ? "1 Byte" : "$bytes Bytes"
    x = bytes / 1024
    units = ("KB", "MB", "GB", "TB")
    u = 1
    while x >= 1024 && u < length(units)
        x /= 1024
        u += 1
    end
    v = round(x, RoundNearestTiesUp; sigdigits = 3)
    return "$(isinteger(v) ? Int(v) : v) $(units[u])"
end

end

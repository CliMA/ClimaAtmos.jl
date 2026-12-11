"""
    any_reltype(found, obj, name, ets, pc = (); warn = true)

Recurse through the properties of `obj` and return whether any of them is an
instance of one of the types in `ets`.

Types that are not `isbits` (`DataType`s, `String`s, closures over boxed
values, ...) cannot be moved into a GPU kernel, so this walks a cache or model
object and reports every offending field by its full property path. Used
through the `@any_reltype` macro, which supplies `found`, `name`, and `pc`.

# Arguments

  - `found`: Accumulator; pass `false` at the top level.
  - `obj`: Object whose properties are searched, recursively.
  - `name`: String used as the root of the reported property paths.
  - `ets`: Tuple of types to look for.
  - `pc = ()`: Property path accumulated so far.

# Keyword Arguments

  - `warn = true`: Emit a `@warn` for each match.
"""
function any_reltype(found, obj, name, ets, pc = (); warn = true)
    for pn in propertynames(obj)
        prop = getproperty(obj, pn)
        pc_full = (pc..., ".", pn)
        pc_string = name * string(join(pc_full))
        for et in ets
            if prop isa et
                warn && @warn "$pc_string::$(typeof(prop)) is a $et"
                found = true
            end
        end
        found = found || any_reltype(found, prop, name, ets, pc_full; warn)
    end
    return found
end
"""
    @any_reltype(obj, ets, warn = true)

Return whether `obj` contains, at any depth, a property that is an instance of
one of the types in the tuple `ets`, warning about each match unless
`warn = false`.

The macro exists to capture the expression text of `obj`, which is used as the
root of the reported property paths.

# Examples

```julia
@any_reltype p (DataType, UnionAll)
```
"""
macro any_reltype(obj, ets, warn = true)
    return :(any_reltype(
        false,
        $(esc(obj)),
        $(string(obj)),
        $(esc(ets));
        warn = $(esc(warn)),
    ))
end

"""
    ColumnSweep <: Function

Supertype for `isbits` column-sweep functors passed to
`DataLayouts.foreach_column`. Its `Adapt.adapt_structure` method overrides
`Adapt`'s `Function` closure walker and checks `isbits(sw)` on the host.
"""
abstract type ColumnSweep <: Function end

function Adapt.adapt_structure(_to, sw::ColumnSweep)
    isbits(sw) || throw(
        ArgumentError(
            "$(typeof(sw)) <: ColumnSweep must be isbits for GPU execution",
        ),
    )
    return sw
end

import ClimaCore: DataLayouts, Fields, Spaces
import StaticArrays as SA
import UnrolledUtilities: unrolled_map

# The data layouts of the `Field`s in a (nested) kernel argument; containers
# keep their structure, and values that are not `Field`s pass through.
@inline _column_data(f::Fields.Field) = Fields.field_values(f)
@inline _column_data(t::Tuple) = unrolled_map(_column_data, t)
@inline _column_data(nt::NamedTuple{K}) where {K} =
    NamedTuple{K}(unrolled_map(_column_data, values(nt)))
@inline _column_data(x) = x

# The mask of the space of the first `Field` with one in a kernel argument.
@inline _find_mask(::Tuple{}) = DataLayouts.NoMask()
@inline function _find_mask(t::Tuple)
    m = _find_mask(first(t))
    return m isa DataLayouts.NoMask ? _find_mask(Base.tail(t)) : m
end
@inline _find_mask(nt::NamedTuple) = _find_mask(values(nt))
@inline _find_mask(f::Fields.Field) = Spaces.get_mask(axes(f))
@inline _find_mask(_) = DataLayouts.NoMask()

"""
    column_length(col)

Return the number of vertical levels of a column argument `col` inside a
`foreach_column_sweep` kernel: `DataLayouts.nlevels(col)` for a
`DataLayouts.DataLayout` and `length(col)` otherwise.
"""
@inline column_length(x::DataLayouts.DataLayout) = DataLayouts.nlevels(x)
@inline column_length(x) = length(x)

"""
    column_buffer([T], col)

Return an uninitialized thread-local `StaticArrays.MVector{Nv, T}` sized from
the level count `Nv = DataLayouts.nlevels(col)` of a serial column slice `col`
inside `foreach_column_sweep` (stack on CPUs, thread-local memory on GPUs).
"""
@inline column_buffer(col) = column_buffer(eltype(col), col)
@inline column_buffer(::Type{T}, col::DataLayouts.DataLayout) where {T} =
    SA.MVector{DataLayouts.nlevels(col), T}(undef)
@inline column_buffer(::Type{T}, ::SA.StaticVector{N}) where {T, N} =
    SA.MVector{N, T}(undef)

"""
    face_buffer([T], col)

Return an uninitialized thread-local `StaticArrays.MVector{Nv + 1, T}` sized
for the `Nv + 1` faces of a cell-center column slice `col` inside
`foreach_column_sweep`.
"""
@inline face_buffer(col) = face_buffer(eltype(col), col)
@inline face_buffer(::Type{T}, col::DataLayouts.DataLayout) where {T} =
    SA.MVector{DataLayouts.nlevels(col) + 1, T}(undef)
@inline face_buffer(::Type{T}, ::SA.StaticVector{N}) where {T, N} =
    SA.MVector{N + 1, T}(undef)

"""
    foreach_column_sweep(f, args...; kwargs...)

Launch the column sweep `f` with `DataLayouts.foreach_column` over the columns
of `args`, which may be `Field`s, data layouts, or nested tuples and named
tuples of them, forwarding `kwargs` (such as `maxregs`) to it. `f` receives
the columns of the data layouts of the `Field`s, so it indexes them by level
without `Fields.field_values`. Each column runs on one thread
(`serial = Val(true)`), which gives the sweep the thread-local buffers of
`column_buffer` and `face_buffer`, and columns outside the mask
of the first masked `Field` are skipped.
"""
@inline foreach_column_sweep(f::F, args...; kwargs...) where {F} =
    DataLayouts.foreach_column(
        f,
        unrolled_map(_column_data, args)...;
        mask = _find_mask(args),
        serial = Val(true),
        kwargs...,
    )

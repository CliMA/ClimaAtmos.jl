# Temporary (not for merging): the steps with which perf/mwe_reduce4.jl simplifies perf/mwe_r1.jl.
# Each step maps a script to its candidate rewrites, which are tried in order.

subs(pairs...) = src -> all(((a, _),) -> occursin(a, src), pairs) ? replace(src, pairs...) : nothing
function numbers(pairs...)
    return src -> begin
        found = filter(((a, _),) -> occursin(a, src), collect(pairs))
        isempty(found) ? nothing : replace(src, found...)
    end
end
line(prefix, replacement) = src -> begin
    lines = split(src, '\n'; keepempty = true)
    k = findfirst(l -> startswith(l, prefix), lines)
    k === nothing ? nothing : replace(src, lines[k] * "\n" => replacement)
end
alts(fs...) = src -> String[s for s in (f(src) for f in fs) if s !== nothing]

function split_top(s)
    (parts, depth, start) = (String[], 0, 1)
    for (k, c) in pairs(s)
        depth += (c in "([") - (c in ")]")
        if c == ',' && depth == 0
            push!(parts, strip(s[start:prevind(s, k)]))
            start = nextind(s, k)
        end
    end
    push!(parts, strip(s[start:end]))
    return parts
end

function inline_substeps(src)
    d = match(r"@inline function substeps\(T, q[^)]*\)\n(.*?)\n    return q\nend\n\n"s, src)
    c = match(r"        @inbounds q = substeps\(([^\n]*)\)\n", src)
    (d === nothing || c === nothing) && return String[]
    (t, q) = split_top(c[1])[1:2]
    body = join(("    " * l for l in split(d[1], '\n')), '\n') * "\n"
    base = replace(src, d.match => "")
    return [replace(base, c.match => head * body) for head in (
        "        @inbounds (T, q) = ($t, $q)\n",
        "        @inbounds q = $q\n        @inbounds T = $t\n",
        "        @inbounds T = $t\n        @inbounds q = $q\n")]
end

function random_inputs(src)
    r = findfirst(r"function inputs\(n\)\n.*?\n    return CuArray\(x\)\nend\n"s, src)
    r === nothing && return String[]
    block = src[r]
    rows = parse(Int, match(r"zeros\(Float32, (\d+), n\)", block)[1])
    new = occursin("200.0f0 + 100.0f0", block) ?
        "inputs(n) = CuArray([200 .+ 100 .* rand(Float32, 1, n); 10.0f0 .^ (-2 .- 36 .* rand(Float32, $(rows - 1), n))])\n" :
        "inputs(n) = CuArray(10.0f0 .^ (-2 .- 36 .* rand(Float32, $rows, n)))\n"
    return [replace(src, block => new)]
end

function simple_results(src)
    r = findfirst(r"function results\(maxregs, out, x\)\n.*?\nend\n"s, src)
    r === nothing && return String[]
    call = match(r"kernel!\(([^)]*)\)", src[r])[1]
    head = "function results(maxregs, out, x)\n    kernel = @cuda launch = false maxregs = maxregs kernel!($call)\n"
    tail = "    return runs, CUDA.registers(kernel)\nend\n"
    return [replace(src, src[r] => head * body * tail) for body in (
        "    runs = [(kernel($call; threads = 256, blocks = 1024); Array(out)) for _ in 1:3]\n",
        "    (; threads, blocks) = launch_configuration(kernel.fun)\n    runs = [(kernel($call; threads, blocks); Array(out)) for _ in 1:3]\n",
        "    runs = [(fill!(out, 0); kernel($call; threads = 256, blocks = 1024); Array(out)) for _ in 1:3]\n")]
end

const NUMBERS = ["0.000375f0" => "1.0f-3", "3000.0f0" => "1000.0f0", "1.25f-7" => "1.0f-7", "273.15f0" => "273.0f0",
    "2.5008f6" => "2.5f6", "2.8344f6" => "3.0f6", "1004.5f0" => "1000.0f0"]

const STEPS = [
    "no epsilon" => alts(subs(" - 1 + 4.540096f-6)" => " - 1)", " / 10.0f0 - 4.540096f-6)" => " / 10.0f0)")),
    "no scale of k" => alts(
        subs("k = 10.0f0 * (q[1] / 0.000375f0 - 1)\n" => "k = q[1] / 0.000375f0 - 1\n", "(log1p(exp(k)) / 10.0f0)" => "log1p(exp(k))"),
        subs("k = 10.0f0 * (q[1] / 0.000375f0 - 1 + 4.540096f-6)\n" => "k = q[1] / 0.000375f0 - 1 + 4.540096f-6\n",
            "(log1p(exp(k)) / 10.0f0 - 4.540096f-6)" => "(log1p(exp(k)) - 4.540096f-6)")),
    "one autoconversion constant" => alts(subs(" * 0.000375f0 / 3000.0f0" => " * 1.25f-7")),
    "increments instead of rates" => alts(subs(") .* (1.0f0 / Δt_sub)\n" => ")\n", "q = q .+ dq_dt .* Δt_sub\n" => "q = q .+ dq_dt\n",
        " / 1004.5f0 * Δt_sub\n" => " / 1004.5f0\n")),
    "no rain" => alts(
        subs(", D_a * Δt_sub * q_lcl)" => ")", "(dq_dt[1] + dq_dt[3])" => "dq_dt[1]", "(x[2, i], x[3, i], x[4, i])" => "(x[2, i], x[3, i])",
            "        @inbounds out[3, i] = q[3]\n" => "", "x = zeros(Float32, 4, n)" => "x = zeros(Float32, 3, n)",
            "for k in 1:3" => "for k in 1:2", "CUDA.zeros(Float32, 3, 2^20)" => "CUDA.zeros(Float32, 2, 2^20)"),
        subs(", D_a * Δt_sub * q_lcl)" => ")", "(2.5008f6 * (dq_dt[1] + dq_dt[3]) + 2.8344f6 * dq_dt[2])" => "2.8344f6 * dq_dt[2]",
            "(x[2, i], x[3, i], x[4, i])" => "(x[2, i], x[3, i])", "        @inbounds out[3, i] = q[3]\n" => "",
            "x = zeros(Float32, 4, n)" => "x = zeros(Float32, 3, n)", "for k in 1:3" => "for k in 1:2",
            "CUDA.zeros(Float32, 3, 2^20)" => "CUDA.zeros(Float32, 2, 2^20)")),
    "no liquid heating" => alts(subs("(2.5008f6 * dq_dt[1] + 2.8344f6 * dq_dt[2])" => "2.8344f6 * dq_dt[2]"),
        subs("(2.5008f6 * (dq_dt[1] + dq_dt[3]) + 2.8344f6 * dq_dt[2])" => "2.8344f6 * dq_dt[2]")),
    "melt rate clamp" => alts(
        subs("ifelse(T > 273.15f0, (T - 273.15f0) * 1.0f-6, 0.0f0)" => "max(T - 273.15f0, 0.0f0) * 1.0f-6"),
        subs("ifelse(T > 273.15f0, (T - 273.15f0) * 1.0f-6, 0.0f0)" => "(T - 273.15f0) * 1.0f-6")),
    "round numbers" => alts(numbers(NUMBERS...)),
    ("round $a" => alts(numbers(a => b)) for (a, b) in NUMBERS)...,
    "no offset in k" => alts(subs("k = q[1] / 1.0f-3 - 1\n" => "k = q[1] / 1.0f-3\n"),
        subs("k = q[1] / 0.000375f0 - 1\n" => "k = q[1] / 0.000375f0\n")),
    "k by multiplication" => alts(subs("k = q[1] / 1.0f-3" => "k = 1000.0f0 * q[1]")),
    "one heating constant" => alts(subs("T += 3.0f6 * dq_dt[2] / 1000.0f0\n" => "T += 3000.0f0 * dq_dt[2]\n"),
        subs("T += (2.5f6 * dq_dt[1] + 3.0f6 * dq_dt[2]) / 1000.0f0\n" => "T += 2500.0f0 * dq_dt[1] + 3000.0f0 * dq_dt[2]\n")),
    "constant nsub" => alts(subs("@inline function substeps(T, q, Δt, nsub)\n" => "@inline function substeps(T, q, Δt)\n",
        "Δt_sub = Δt / nsub\n" => "Δt_sub = Δt / 3\n", "for _ in 1:nsub\n" => "for _ in 1:3\n",
        "function kernel!(out, x, Δt, nsub)\n" => "function kernel!(out, x, Δt)\n", "), Δt, nsub)\n" => "), Δt)\n",
        "kernel!(out, x, 10.0f0, 3)" => "kernel!(out, x, 10.0f0)", "kernel(out, x, 10.0f0, 3;" => "kernel(out, x, 10.0f0;")),
    "constant Δt" => alts(
        subs("@inline function substeps(T, q, Δt)\n" => "@inline function substeps(T, q)\n", "Δt_sub = Δt / 3\n" => "Δt_sub = 10.0f0 / 3\n",
            "function kernel!(out, x, Δt)\n" => "function kernel!(out, x)\n", "), Δt)\n" => "))\n",
            "kernel!(out, x, 10.0f0)" => "kernel!(out, x)", "kernel(out, x, 10.0f0;" => "kernel(out, x;"),
        subs("@inline function substeps(T, q, Δt, nsub)\n" => "@inline function substeps(T, q, nsub)\n",
            "Δt_sub = Δt / nsub\n" => "Δt_sub = 10.0f0 / nsub\n", "function kernel!(out, x, Δt, nsub)\n" => "function kernel!(out, x, nsub)\n",
            "), Δt, nsub)\n" => "), nsub)\n", "kernel!(out, x, 10.0f0, 3)" => "kernel!(out, x, 3)", "kernel(out, x, 10.0f0, 3;" => "kernel(out, x, 3;")),
    "unit substep" => alts(subs("    Δt_sub = 10.0f0 / 3\n" => "", " * Δt_sub" => "")),
    "constant initial temperature" => alts((subs("substeps(x[1, i], (x[2, i], x[3, i], x[4, i])" => "substeps($t, (x[1, i], x[2, i], x[3, i])",
            "x = zeros(Float32, 4, n)" => "x = zeros(Float32, 3, n)",
            "        x[1, j] = 200.0f0 + 100.0f0 * Float32((j * 0.7548776662) % 1)\n" => "", "x[1 + k, j]" => "x[k, j]") for t in ("280.0f0", "300.0f0"))...,
        (subs("substeps(x[1, i], (x[2, i], x[3, i])" => "substeps($t, (x[1, i], x[2, i])",
            "x = zeros(Float32, 3, n)" => "x = zeros(Float32, 2, n)",
            "        x[1, j] = 200.0f0 + 100.0f0 * Float32((j * 0.7548776662) % 1)\n" => "", "x[1 + k, j]" => "x[k, j]") for t in ("280.0f0", "300.0f0"))...),
    "random inputs" => random_inputs,
    "simpler results" => simple_results,
    "no clamp before the loop" => alts(subs("    q = max.(q, 0.0f0)\n    Δt_sub" => "    Δt_sub"), subs("    q = max.(q, 0.0f0)\n    for _" => "    for _")),
    "no clamp in the loop" => alts(subs("        q = max.(q, 0.0f0)\n" => "")),
    "simpler autoconversion" => alts(subs("log1p(exp(k))" => "exp(k)"), subs("log1p(exp(k))" => "max(k, 0.0f0)")),
    "no ice melt" => alts(line("        D_m = ", "        D_m = 0.0f0\n")),
    "no temperature update" => alts(line("        T += ", "")),
    "one point per thread" => alts(subs("    stride = gridDim().x * blockDim().x\n" => "",
        "    while i <= size(out, 2)\n" => "    if i <= size(out, 2)\n", "        i += stride\n" => "")),
    "inline substeps" => inline_substeps,
]

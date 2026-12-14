# The numerics report as a PDF: the markdown that `NumericsMetrics.report_markdown`
# writes, laid out on A4 pages with its tables and figures. Included in `NumericsPlots`.
#
# Only the markdown subset of the report is read: headings, `<details>` summaries (as
# headings), tables, `<img>` figures, code blocks and paragraphs with `**bold**` and
# `code` spans. Status words (PASS, FAIL, WARN, NOTE, N/A) are drawn bold in color.

const PAGE = (width = 595.0, height = 842.0, margin = 36.0) # A4, in points
const FONT = (body = 8.5, table = 6.8, code = 6.5, h1 = 15.0, h2 = 12.5, h3 = 10.5)
const LINE = 1.3 # line height, in font sizes

# Status words of the report, drawn bold in their color.
const STATUS_COLORS = Dict(
    "PASS" => COLORS[3],
    "FAIL" => :red3,
    "WARN" => :darkorange2,
    "NOTE" => COLORS[1],
    "N/A" => :gray55,
    "WORSE" => :red3,
    "FAILING" => :red3,
    "CHANGED" => COLORS[4],
    "BETTER" => COLORS[3],
)

interval(a, b) = CM.Makie.IntervalSets.ClosedInterval(a, b)

const FONTS = Dict{Bool, Any}()
font_of(bold) = get!(
    () -> CM.Makie.to_font(bold ? "TeX Gyre Heros Makie Bold" : "TeX Gyre Heros Makie"),
    FONTS,
    bold,
)

"""
    report_blocks(markdown)

The blocks of a report: named tuples with `kind` (`:heading`, `:paragraph`, `:table`,
`:image`, `:code`) and `level`, `text`, `rows` or `src`.
"""
function report_blocks(markdown)
    blocks = NamedTuple[]
    paragraph = String[]
    flush!() = (
        isempty(paragraph) ||
            push!(blocks, (; kind = :paragraph, text = join(paragraph, " ")));
        empty!(paragraph))
    lines = split(markdown, '\n')
    i = 0
    while i < length(lines)
        i += 1
        line = strip(lines[i])
        if isempty(line) || line == "</details>"
            flush!()
        elseif startswith(line, "```")
            flush!()
            code = String[]
            while i < length(lines) && !startswith(strip(lines[i + 1]), "```")
                i += 1
                push!(code, lines[i])
            end
            i += 1
            push!(blocks, (; kind = :code, text = join(code, "\n")))
        elseif (m = match(r"^(#+)\s+(.*)$", line)) !== nothing
            flush!()
            push!(blocks, (; kind = :heading, level = length(m[1]), text = m[2]))
        elseif (m = match(r"<summary>(.*)</summary>", line)) !== nothing
            flush!()
            text = replace(m[1], r"</?b>" => "")
            push!(blocks, (; kind = :heading, level = occursin("<b>", m[1]) ? 2 : 3, text))
        elseif (m = match(r"<img src=\"([^\"]+)\"", line)) !== nothing
            flush!()
            push!(blocks, (; kind = :image, src = m[1]))
        elseif startswith(line, "- ")
            flush!()
            push!(blocks, (; kind = :paragraph, text = "• " * line[3:end]))
        elseif startswith(line, "|")
            flush!()
            rows = Vector{String}[]
            while true
                l = strip(lines[i])
                occursin(r"^\|[-|\s]+\|$", l) || push!(rows, table_cells(l))
                (i < length(lines) && startswith(strip(lines[i + 1]), "|")) || break
                i += 1
            end
            push!(blocks, (; kind = :table, rows))
        else
            push!(paragraph, line)
        end
    end
    flush!()
    return blocks
end

table_cells(line) = [
    strip(replace(c, "\\|" => "|")) for
    c in split(strip(line)[2:(end - 1)], r"(?<!\\)\|")
]

"""
    tokens(text; bold = false)

The words of a line of the report, each `(text, bold, color)`: `**` toggles bold, code
spans and HTML tags are dropped, and status words are bold in their color.
"""
function tokens(text; bold = false)
    text = replace(text, "`" => "", r"</?[a-z]+[^>]*>" => "")
    out = Tuple{String, Bool, Any}[]
    for part in split(text, "**"; keepempty = true)
        for word in split(part, ' '; keepempty = false)
            color = get(STATUS_COLORS, rstrip(word, ':'), nothing)
            push!(out, (String(word), bold || !isnothing(color), something(color, :black)))
        end
        bold = !bold
    end
    return out
end

text_width(s, bold, size) =
    CM.Makie.widths(CM.Makie.text_bb(s, font_of(bold), size))[1]

"""
    wrap(tokens, width, size)

The tokens split into lines no wider than `width` (a word wider than a line is cut).
"""
function wrap(toks, width, size)
    lines = [Tuple{String, Bool, Any}[]]
    used = 0.0
    space = text_width("a a", false, size) - 2 * text_width("a", false, size)
    for (word, bold, color) in toks
        w = text_width(word, bold, size)
        while w > width && length(word) > 1
            # cut a word too long for a line
            n = max(1, floor(Int, length(word) * width / w) - 1)
            head = join(collect(word)[1:n])
            isempty(lines[end]) || push!(lines, Tuple{String, Bool, Any}[])
            push!(lines[end], (head, bold, color))
            push!(lines, Tuple{String, Bool, Any}[])
            used = 0.0
            word = join(collect(word)[(n + 1):end])
            w = text_width(word, bold, size)
        end
        if !isempty(lines[end]) && used + space + w > width
            push!(lines, Tuple{String, Bool, Any}[])
            used = 0.0
        end
        used += (isempty(lines[end]) ? 0.0 : space) + w
        push!(lines[end], (word, bold, color))
    end
    return lines
end

function rich_line(line)
    parts = Any[]
    for (k, (word, bold, color)) in enumerate(line)
        k > 1 && push!(parts, " ")
        push!(parts, CM.rich(word; color, font = bold ? :bold : :regular))
    end
    return CM.rich(parts...)
end

"""
    column_widths(natural, width)

Widths of table columns that fit in `width`: the natural widths if they fit, otherwise
the widest columns are narrowed to a common width (their text wraps).
"""
function column_widths(natural, width)
    sum(natural) <= width && return natural
    sorted = sort(natural)
    n = length(natural)
    below = 0.0
    for (k, w) in enumerate(sorted)
        cap = (width - below) / (n - k + 1)
        cap <= w && return min.(natural, cap)
        below += w
    end
    return natural
end

"""
A page under construction: its figure and the height used from the top.
"""
mutable struct Page
    figure::Any
    y::Float64
    number::Int
end

function new_page(number)
    fig = CM.Figure(; size = (PAGE.width, PAGE.height), figure_padding = 0)
    CM.text!(fig.scene, PAGE.width / 2, PAGE.margin / 2; text = string(number),
        fontsize = 7, color = :gray50, align = (:center, :center), space = :pixel)
    return Page(fig, PAGE.margin, number)
end

remaining(page) = PAGE.height - PAGE.margin - page.y

function draw_line!(page, line, x, size)
    isempty(line) && return nothing
    CM.text!(page.figure.scene, x, PAGE.height - page.y; text = rich_line(line),
        fontsize = size, align = (:left, :top), space = :pixel)
end

"""
    image_size(image, width)

Width and height at which a figure (a file or a loaded image) is drawn: the page width,
or less to fit the page height with room for a heading above it.
"""
image_size(file::AbstractString, width) =
    isfile(file) ? image_size(CM.FileIO.load(file), width) : (0.0, 0.0)
function image_size(img, width)
    h_img, w_img = size(img)
    w, h = width, width * h_img / w_img
    maxh = PAGE.height - 2 * PAGE.margin - 4 * FONT.h3 * LINE
    h > maxh && ((w, h) = (maxh * w_img / h_img, maxh))
    return w, h
end

"""
    report_pdf(markdown, file; image_dir)

Write the report `markdown` as a PDF to `file`; figures are read from `image_dir`.
"""
function report_pdf(markdown, file; image_dir)
    blocks = report_blocks(markdown)
    surface = CM.Cairo.CairoPDFSurface(file, PAGE.width, PAGE.height)
    width = PAGE.width - 2 * PAGE.margin
    page = new_page(1)
    function finish_page!()
        screen = CM.Screen(page.figure.scene,
            CM.ScreenConfig(1.0, 1.0, :good, true, false, nothing), surface)
        CM.cairo_draw(screen, page.figure.scene)
        CM.Cairo.show_page(screen.context)
        page = new_page(page.number + 1)
    end
    ensure!(h) = (h > remaining(page) && page.y > PAGE.margin + 1) && finish_page!()
    for (k, b) in enumerate(blocks)
        if b.kind == :heading
            fs = b.level == 1 ? FONT.h1 : b.level == 2 ? FONT.h2 : FONT.h3
            # a heading stays with a figure that follows it
            next = k < length(blocks) ? blocks[k + 1] : nothing
            following =
                !isnothing(next) && next.kind == :image ?
                image_size(joinpath(image_dir, basename(next.src)), width)[2] : 0.0
            # a section of an experiment starts a page
            b.level == 2 && page.y > PAGE.margin + 1 && finish_page!()
            lines = wrap(tokens(b.text; bold = true), width, fs)
            ensure!(length(lines) * fs * LINE + 4 * FONT.body + following)
            page.y += page.y > PAGE.margin + 1 ? 0.6 * fs : 0.0
            for l in lines
                draw_line!(page, l, PAGE.margin, fs)
                page.y += fs * LINE
            end
            page.y += 0.3 * fs
        elseif b.kind == :paragraph
            for l in wrap(tokens(b.text), width, FONT.body)
                ensure!(FONT.body * LINE)
                draw_line!(page, l, PAGE.margin, FONT.body)
                page.y += FONT.body * LINE
            end
            page.y += 0.5 * FONT.body
        elseif b.kind == :code
            for l in split(b.text, '\n')
                for w in wrap(tokens(l), width, FONT.code)
                    ensure!(FONT.code * LINE)
                    draw_line!(page, w, PAGE.margin + 6, FONT.code)
                    page.y += FONT.code * LINE
                end
            end
            page.y += 0.5 * FONT.body
        elseif b.kind == :table
            fs = FONT.table
            pad = 3.0
            rows =
                [[tokens(c; bold = r == 1) for c in row] for (r, row) in enumerate(b.rows)]
            ncol = maximum(length, rows)
            natural = [
                maximum(
                    r ->
                        c <= length(r) ?
                        sum(t -> text_width(t[1], t[2], fs), r[c];
                            init = 0.0) + text_width(" ", false, fs) * length(r[c]) :
                        0.0,
                    rows) + 2 * pad for c in 1:ncol
            ]
            widths = column_widths(natural, width)
            cells = [
                [c <= length(r) ? wrap(r[c], widths[c] - 2 * pad, fs) : [] for
                    c in 1:ncol] for r in rows
            ]
            height(r) = maximum(length, cells[r]; init = 1) * fs * LINE + pad
            function draw_row!(r)
                top = PAGE.height - page.y
                r == 1 && CM.poly!(page.figure.scene,
                    CM.Rect2f(PAGE.margin, top - height(r), sum(widths), height(r));
                    color = :gray90, space = :pixel)
                r > 1 && CM.lines!(page.figure.scene,
                    [PAGE.margin, PAGE.margin + sum(widths)], [top, top];
                    color = :gray85, linewidth = 0.4, space = :pixel)
                x = PAGE.margin
                for c in 1:ncol
                    y0 = page.y
                    page.y += pad / 2
                    for l in cells[r][c]
                        draw_line!(page, l, x + pad, fs)
                        page.y += fs * LINE
                    end
                    page.y = y0
                    x += widths[c]
                end
                page.y += height(r)
            end
            ensure!(height(1) + (length(rows) > 1 ? height(2) : 0.0))
            draw_row!(1)
            for r in 2:length(rows)
                if height(r) > remaining(page)
                    finish_page!()
                    draw_row!(1) # the header again
                end
                draw_row!(r)
            end
            page.y += FONT.body
        elseif b.kind == :image
            path = joinpath(image_dir, basename(b.src))
            isfile(path) || continue
            img = CM.FileIO.load(path)
            w, h = image_size(img, width)
            # a figure goes whole onto a page, on a new one if less than it is left
            h > remaining(page) && finish_page!()
            x0 = PAGE.margin + (width - w) / 2
            top = PAGE.height - page.y
            CM.image!(page.figure.scene, interval(x0, x0 + w), interval(top - h, top),
                rotr90(img);
                space = :pixel)
            page.y += h + FONT.body
        end
    end
    page.y > PAGE.margin + 1 && finish_page!()
    CM.Cairo.finish(surface)
    return file
end

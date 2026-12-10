# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-Julia SVG scales, nice uniform-decimal tick generation, XML escaping,
NaN-splitting path builders, 33-stop ColorBrewer Blues/RdBu LUTs, theme structs,
and minimal RFC 8259 JSON parser for static SVG/PNG/PDF export.
"""

# =============================================================================
# Theme Engine (:default and :dark, :cross_section and :time_series profiles)
# =============================================================================

struct _SVGTheme
    name::Symbol
    profile::Symbol
    frame::Symbol
    ci_style::Symbol
    bg::String
    panel_bg::String
    ink::String
    ink_strong::String
    ink_title::String
    ink_muted::String
    ink_faint::String
    spine::String
    grid::String
    zero_ink::String
    alert::String
    forecast_tint::String
    missing_fill::String
    series::Vector{String}
end

"""
    _svg_theme(theme=:default; profile=:time_series, frame=:auto, ci_style=:auto) -> _SVGTheme

Resolve color tokens and structural frame/CI defaults for `:default` (pure
white sheet) or `:dark` themes under `:cross_section` or `:time_series`
profiles. Throws `ArgumentError` on invalid symbol options.
"""
function _svg_theme(theme::Symbol=:default;
                    profile::Symbol=:time_series,
                    frame::Symbol=:auto,
                    ci_style::Symbol=:auto):: _SVGTheme
    theme in (:default, :dark) ||
        throw(ArgumentError("theme must be :default or :dark, got :$theme"))
    profile in (:cross_section, :time_series) ||
        throw(ArgumentError("profile must be :cross_section or :time_series, got :$profile"))
    frame in (:auto, :open, :box) ||
        throw(ArgumentError("frame must be :auto, :open, or :box, got :$frame"))
    ci_style in (:auto, :band_dashed, :band, :dashed, :whisker) ||
        throw(ArgumentError("ci_style must be :auto, :band_dashed, :band, :dashed, or :whisker, got :$ci_style"))

    eff_frame = frame === :auto ? (profile === :cross_section ? :open : :box) : frame
    eff_ci = ci_style === :auto ? (profile === :cross_section ? :whisker : :band_dashed) : ci_style

    if theme === :default
        return _SVGTheme(
            :default, profile, eff_frame, eff_ci,
            "#FFFFFF", "#FFFFFF", "#1F2937", "#111827", "#111827",
            "#4B5563", "#6B7280", "#1F2937", "#E5E7EB", "#1F2937",
            _PLOT_ALERT, "#F8FAFC", "#D9D9D9", copy(_PLOT_SERIES),
        )
    else
        return _SVGTheme(
            :dark, profile, eff_frame, eff_ci,
            "#0f1419", "#171d24", "#d6d9de", "#e5e7eb", "#f3f4f6",
            "#9aa0a8", "#7f858d", "#6b7280", "#262c34", "#8a919b",
            _PLOT_ALERT_DARK, "#1e2630", "#3a4149", copy(_PLOT_SERIES_DARK),
        )
    end
end

"""
    _resolve_svg_color(c, theme) -> String

Map light-theme series hex tokens, CSS custom property names (`var(--mem-*)`),
and legacy alert/zero hex codes onto concrete resolved hex attributes for
standalone SVG 1.1 consumers.
"""
function _resolve_svg_color(c::AbstractString, th::_SVGTheme)::String
    s = strip(String(c))
    isempty(s) && return th.ink
    sl = lowercase(s)
    if sl == "var(--mem-alert)" || sl == lowercase(_PLOT_ALERT) || sl == "#d62728"
        return th.alert
    elseif sl == "var(--mem-zero)" || sl == lowercase(_PLOT_ZERO)
        return th.zero_ink
    elseif sl == "var(--mem-forecast-tint)"
        return th.forecast_tint
    elseif sl == "var(--mem-ink-muted)"
        return th.ink_muted
    elseif sl == "var(--mem-ink-strong)"
        return th.ink_strong
    elseif sl == "var(--mem-ink-faint)"
        return th.ink_faint
    elseif startswith(sl, "var(--mem-series-") && endswith(sl, ")")
        idx_str = sl[18:end-1]
        idx = tryparse(Int, idx_str)
        idx !== nothing && 1 <= idx <= length(th.series) && return th.series[idx]
    end
    for i in eachindex(_PLOT_SERIES)
        sl == lowercase(_PLOT_SERIES[i]) && return th.series[i]
    end
    return s
end

# =============================================================================
# XML Escaping & Path Builders
# =============================================================================

"""
    _esc_xml(s) -> String

Escape `& < > " '` for XML attributes and text nodes, normalizing `\\t`, `\\n`,
and `\\r` (collapsing `\\r\\n`) to single spaces and stripping illegal XML 1.0
control characters below `0x20`.
"""
function _esc_xml(s::AbstractString)::String
    io = IOBuffer()
    prev_cr = false
    for c in String(s)
        cp = UInt32(c)
        if c == '\r'
            write(io, ' ')
            prev_cr = true
        elseif c == '\n'
            if !prev_cr
                write(io, ' ')
            end
            prev_cr = false
        elseif c == '\t'
            write(io, ' ')
            prev_cr = false
        elseif cp < 0x20
            prev_cr = false
            continue
        elseif c == '&'
            write(io, "&amp;")
            prev_cr = false
        elseif c == '<'
            write(io, "&lt;")
            prev_cr = false
        elseif c == '>'
            write(io, "&gt;")
            prev_cr = false
        elseif c == '"'
            write(io, "&quot;")
            prev_cr = false
        elseif c == '\''
            write(io, "&#39;")
            prev_cr = false
        else
            write(io, c)
            prev_cr = false
        end
    end
    return String(take!(io))
end

"""Format a pixel coordinate cleanly with at most 2 decimals and no `-0.00`."""
function _svg_num(x::Real)::String
    v = Float64(x)
    !isfinite(v) && return "0"
    abs(v) < 0.005 && (v = 0.0)
    s = Printf.@sprintf("%.2f", v)
    endswith(s, ".00") && return s[1:end-3]
    endswith(s, "0") && occursin('.', s) && return s[1:end-1]
    return s
end

"""Build an SVG `<path d="...">` polyline splitting segments at non-finite points."""
function _svg_polyline_path(xs::AbstractVector{<:Real}, ys::AbstractVector{<:Real}, sx, sy)::String
    io = IOBuffer()
    in_seg = false
    n = min(length(xs), length(ys))
    for i in 1:n
        xv = Float64(xs[i]); yv = Float64(ys[i])
        if isfinite(xv) && isfinite(yv)
            px = sx(xv); py = sy(yv)
            if isfinite(px) && isfinite(py)
                write(io, in_seg ? 'L' : 'M')
                write(io, _svg_num(px), ',', _svg_num(py))
                in_seg = true
                continue
            end
        end
        in_seg = false
    end
    return String(take!(io))
end

"""Build a closed SVG `<path d="...">` ribbon polygon splitting at non-finite points."""
function _svg_band_path(xs::AbstractVector{<:Real}, los::AbstractVector{<:Real},
                        his::AbstractVector{<:Real}, sx, sy)::String
    n = min(length(xs), length(los), length(his))
    io = IOBuffer()
    i = 1
    while i <= n
        while i <= n && !(isfinite(xs[i]) && isfinite(los[i]) && isfinite(his[i]))
            i += 1
        end
        i > n && break
        j = i
        while j < n && isfinite(xs[j + 1]) && isfinite(los[j + 1]) && isfinite(his[j + 1])
            j += 1
        end
        for k in i:j
            write(io, k == i ? 'M' : 'L')
            write(io, _svg_num(sx(xs[k])), ',', _svg_num(sy(his[k])))
        end
        for k in j:-1:i
            write(io, 'L')
            write(io, _svg_num(sx(xs[k])), ',', _svg_num(sy(los[k])))
        end
        write(io, 'Z')
        i = j + 1
    end
    return String(take!(io))
end

# =============================================================================
# Scales
# =============================================================================

struct _LinearScale
    d0::Float64
    d1::Float64
    r0::Float64
    r1::Float64
end

function (s::_LinearScale)(v::Real)::Float64
    span = s.d1 - s.d0
    abs(span) <= eps(Float64) * max(abs(s.d0), abs(s.d1), 1.0) && return 0.5 * (s.r0 + s.r1)
    return s.r0 + ((Float64(v) - s.d0) / span) * (s.r1 - s.r0)
end

struct _LogScale
    d0::Float64
    d1::Float64
    r0::Float64
    r1::Float64
    function _LogScale(d0::Real, d1::Real, r0::Real, r1::Real)
        lo = max(Float64(d0), 1e-12)
        hi = max(Float64(d1), lo * 1.0001)
        new(lo, hi, Float64(r0), Float64(r1))
    end
end

function (s::_LogScale)(v::Real)::Float64
    vc = clamp(Float64(v), s.d0, s.d1)
    l0 = log10(s.d0); l1 = log10(s.d1)
    span = l1 - l0
    span <= eps(Float64) && return 0.5 * (s.r0 + s.r1)
    return s.r0 + ((log10(vc) - l0) / span) * (s.r1 - s.r0)
end

struct _BandScale
    domain::Vector{String}
    index::Dict{String,Int}
    r0::Float64
    r1::Float64
    step::Float64
    bw::Float64
    offset::Float64
    function _BandScale(domain::Vector{String}, r0::Real, r1::Real, padding::Real=0.15)
        n = length(domain)
        idx = Dict{String,Int}()
        for (i, k) in enumerate(domain)
            haskey(idx, k) || (idx[k] = i)
        end
        span = Float64(r1) - Float64(r0)
        p = clamp(Float64(padding), 0.0, 0.9)
        if n == 0
            return new(domain, idx, Float64(r0), Float64(r1), 0.0, 0.0, 0.0)
        end
        st = span / max(n + p, 1.0)
        bw = st * (1.0 - p)
        off = p * st
        new(domain, idx, Float64(r0), Float64(r1), st, bw, off)
    end
end

function (s::_BandScale)(key::AbstractString)::Float64
    i = get(s.index, String(key), 1)
    return s.r0 + s.offset + (i - 1) * s.step
end

_bandwidth(s::_BandScale)::Float64 = abs(s.bw)
_band_center(s::_BandScale, key::AbstractString)::Float64 = s(key) + 0.5 * s.bw

# =============================================================================
# Nice Ticks (Uniform Fixed-Decimal Formatting)
# =============================================================================

function _nice_step(range_val::Float64, round_flag::Bool)::Float64
    exp10 = floor(log10(max(range_val, 1e-15)))
    f = range_val / (10.0^exp10)
    nf = if round_flag
        f < 1.5 ? 1.0 : (f < 3.0 ? 2.0 : (f < 7.0 ? 5.0 : 10.0))
    else
        f <= 1.0 ? 1.0 : (f <= 2.0 ? 2.0 : (f <= 5.0 ? 5.0 : 10.0))
    end
    return nf * (10.0^exp10)
end

function _format_uniform_ticks(vals::Vector{Float64})::Vector{String}
    isempty(vals) && return String[]
    max_abs = maximum(abs, vals)
    min_nonzero = minimum((abs(v) for v in vals if abs(v) > 0.0); init=0.0)
    uvals = sort(unique(vals))
    min_diff = length(uvals) >= 2 ? minimum(diff(uvals)) : max_abs
    if max_abs >= 1e6 || (min_nonzero > 0.0 && max_abs < 1e-3)
        sci_d = (min_diff > 0.0 && max_abs > 0.0 && min_diff / max_abs < 1e-2) ? 4 : 2
        fmt_sci = Printf.Format("%.$(sci_d)e")
        return String[Printf.format(fmt_sci, abs(v) < 1e-15 * max(max_abs, 1.0) ? 0.0 : v) for v in vals]
    end
    # Determine minimum shared decimal count so every adjacent distinct tick differs cleanly
    decimals = -1
    for d in 0:8
        scale = 10.0^d
        rounded = [round(v * scale) for v in uvals]
        if length(unique(rounded)) == length(uvals) &&
           all(v -> abs(v * scale - round(v * scale)) < 0.05, vals)
            decimals = d
            break
        end
    end
    if decimals < 0
        scale8 = 10.0^8
        if length(unique([round(v * scale8) for v in uvals])) == length(uvals)
            decimals = 8
        else
            sci_d = clamp(ceil(Int, -log10(max(min_diff / max(max_abs, 1e-30), 1e-12))) + 1, 4, 10)
            fmt_sci = Printf.Format("%.$(sci_d)e")
            return String[Printf.format(fmt_sci, v) for v in vals]
        end
    end
    # If all values are whole integers within tolerance and ticks are at least 0.5 apart, force 0 decimals
    if (length(uvals) <= 1 || min_diff >= 0.5) && all(v -> abs(v - round(v)) < 1e-9, vals)
        decimals = 0
    end
    fmt_str = Printf.Format("%.$(decimals)f")
    out = String[]
    for v in vals
        vc = abs(v) < 0.5 * 10.0^(-decimals - 2) ? 0.0 : v
        s = Printf.format(fmt_str, vc)
        startswith(s, "-0") && all(c -> c in ('-', '0', '.'), s) && (s = s[2:end])
        push!(out, s)
    end
    return out
end

"""
    _svg_nice_ticks(lo, hi, target_n=6; integer=false) -> (values::Vector{Float64}, labels::Vector{String})

Generate Wilkinson/Heckbert nice ticks covering `[lo, hi]` with uniform decimal
precision across all tick labels on the axis (`"0.00"`, `"0.25"`, `"0.50"`),
or strictly integer ticks when `integer=true`.
"""
function _svg_nice_ticks(lo::Real, hi::Real, target_n::Int=6; integer::Bool=false)
    l = Float64(lo); h = Float64(hi)
    if !isfinite(l) || !isfinite(h)
        l, h = 0.0, 1.0
    end
    l > h && ((l, h) = (h, l))
    tn = max(target_n, 2)

    if integer
        a = ceil(Int, l); b = floor(Int, h)
        if b < a
            center = round(Int, 0.5 * (l + h))
            return (Float64[center], String[string(center)])
        end
        span = max(b - a, 1)
        raw_step = max(1.0, span / max(tn - 1, 1))
        step = max(1, round(Int, _nice_step(raw_step, true)))
        # Keep tick positions strictly inside [l, h] for integer discrete axes
        first_v = a
        vals = Float64[]
        v = first_v
        while v <= b && length(vals) < 64
            push!(vals, Float64(v))
            v += step
        end
        if isempty(vals)
            vals = Float64[first_v]
        end
        return (vals, String[string(round(Int, x)) for x in vals])
    end

    if abs(h - l) <= 1e-12 * max(abs(l), abs(h), 1.0)
        pad = abs(l) > 0 ? 0.1 * abs(l) : 1.0
        l -= pad; h += pad
    end
    raw_span = h - l
    step = _nice_step(raw_span / max(tn - 1, 1), true)
    step <= 0 && (step = 1.0)
    vals = Float64[]
    for attempt in 1:2
        empty!(vals)
        t_lo = ceil((l - 1e-9 * step) / step) * step
        t_hi = floor((h + 1e-9 * step) / step) * step
        n_steps = clamp(round(Int, (t_hi - t_lo) / step), 0, 32)
        for k in 0:n_steps
            v = t_lo + k * step
            v >= l - 1e-9 * step && v <= h + 1e-9 * step && push!(vals, v)
        end
        length(vals) >= 3 && break
        step = _nice_step(raw_span / max(2 * tn - 1, 2), true)
        step <= 0 && break
    end
    if isempty(vals)
        vals = Float64[l, h]
    end
    return (vals, _format_uniform_ticks(vals))
end

# =============================================================================
# 33-Stop Exact Blues (Sequential) & Reversed RdBu (Diverging) Color LUTs
# =============================================================================

const _BLUES_9 = NTuple{3,Int}[
    (0xf7, 0xfb, 0xff), (0xde, 0xeb, 0xf7), (0xc6, 0xdb, 0xef),
    (0x9e, 0xca, 0xe1), (0x6b, 0xae, 0xd6), (0x42, 0x92, 0xc6),
    (0x21, 0x71, 0xb5), (0x08, 0x51, 0x9c), (0x08, 0x30, 0x6b),
]

const _BLUES_DARK_9 = NTuple{3,Int}[
    (0x1a, 0x26, 0x36), (0x1c, 0x35, 0x4d), (0x1e, 0x46, 0x67),
    (0x21, 0x5b, 0x84), (0x29, 0x73, 0xa2), (0x3c, 0x8f, 0xc0),
    (0x5c, 0xae, 0xdb), (0x88, 0xcc, 0xee), (0xba, 0xe6, 0xfd),
]

const _RDBU_REV_11 = NTuple{3,Int}[
    (0x05, 0x30, 0x61), (0x21, 0x66, 0xac), (0x43, 0x93, 0xc3),
    (0x92, 0xc5, 0xde), (0xd1, 0xe5, 0xf0), (0xf7, 0xf7, 0xf7),
    (0xfd, 0xdb, 0xc7), (0xf4, 0xa5, 0x82), (0xd6, 0x60, 0x4d),
    (0xb2, 0x18, 0x2b), (0x67, 0x00, 0x1f),
]

function _build_33_lut(stops::Vector{NTuple{3,Int}})::Vector{NTuple{3,Int}}
    m = length(stops)
    out = Vector{NTuple{3,Int}}(undef, 33)
    for i in 1:33
        u = ((i - 1) / 32.0) * (m - 1)
        idx = clamp(floor(Int, u) + 1, 1, m - 1)
        f = u - (idx - 1)
        c0 = stops[idx]; c1 = stops[idx + 1]
        r = round(Int, c0[1] + f * (c1[1] - c0[1]))
        g = round(Int, c0[2] + f * (c1[2] - c0[2]))
        b = round(Int, c0[3] + f * (c1[3] - c0[3]))
        out[i] = (r, g, b)
    end
    return out
end

const _BLUES_LUT = _build_33_lut(_BLUES_9)
const _BLUES_DARK_LUT = _build_33_lut(_BLUES_DARK_9)
const _RDBU_LUT = _build_33_lut(_RDBU_REV_11)

function _lut_color(lut::Vector{NTuple{3,Int}}, t::Real)::String
    tc = isnan(t) ? 0.5 : clamp(Float64(t), 0.0, 1.0)
    u = tc * 32.0
    idx = clamp(floor(Int, u) + 1, 1, 32)
    f = u - (idx - 1)
    c0 = lut[idx]; c1 = lut[idx + 1]
    r = clamp(round(Int, c0[1] + f * (c1[1] - c0[1])), 0, 255)
    g = clamp(round(Int, c0[2] + f * (c1[2] - c0[2])), 0, 255)
    b = clamp(round(Int, c0[3] + f * (c1[3] - c0[3])), 0, 255)
    return Printf.@sprintf("#%02x%02x%02x", r, g, b)
end

_svg_color_blues(t::Real)::String = _lut_color(_BLUES_LUT, t)
_svg_color_rdbu(t::Real)::String = _lut_color(_RDBU_LUT, t)

# =============================================================================
# Minimal Pure-Julia RFC 8259 JSON Parser
# =============================================================================

@inline function _pj_skip_ws(s::AbstractString, i::Int)::Int
    n = lastindex(s)
    while i <= n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')
        i = nextind(s, i)
    end
    return i
end

function _pj_parse_string(s::AbstractString, i::Int)
    io = IOBuffer()
    n = lastindex(s)
    j = nextind(s, i)
    while j <= n
        c = s[j]
        if c == '"'
            return (String(take!(io)), nextind(s, j))
        elseif c == '\\'
            j = nextind(s, j)
            j <= n || throw(ArgumentError("Invalid JSON: unterminated escape"))
            e = s[j]
            if     e == '"';  write(io, '"')
            elseif e == '\\'; write(io, '\\')
            elseif e == '/';  write(io, '/')
            elseif e == 'n';  write(io, '\n')
            elseif e == 'r';  write(io, '\r')
            elseif e == 't';  write(io, '\t')
            elseif e == 'b';  write(io, '\b')
            elseif e == 'f';  write(io, '\f')
            elseif e == 'u'
                hexs = ""
                for _ in 1:4
                    j = nextind(s, j)
                    j <= n || throw(ArgumentError("Invalid JSON: short \\u escape"))
                    hexs *= string(s[j])
                end
                write(io, Char(parse(UInt16, hexs; base=16)))
            else
                throw(ArgumentError("Invalid JSON: unknown escape \\$e"))
            end
            j = nextind(s, j)
        else
            write(io, c)
            j = nextind(s, j)
        end
    end
    throw(ArgumentError("Invalid JSON: unterminated string"))
end

function _pj_parse_value(s::AbstractString, i::Int)
    i = _pj_skip_ws(s, i)
    n = lastindex(s)
    i <= n || throw(ArgumentError("Invalid JSON: unexpected end of input"))
    c = s[i]
    if c == '"'
        return _pj_parse_string(s, i)
    elseif c == '{'
        d = Dict{String,Any}()
        j = _pj_skip_ws(s, nextind(s, i))
        if j <= n && s[j] == '}'
            return (d, nextind(s, j))
        end
        while true
            j = _pj_skip_ws(s, j)
            s[j] == '"' || throw(ArgumentError("Invalid JSON: expected object key at $j"))
            k, j = _pj_parse_string(s, j)
            j = _pj_skip_ws(s, j)
            (j <= n && s[j] == ':') || throw(ArgumentError("Invalid JSON: expected ':' after key at $j"))
            val, j = _pj_parse_value(s, nextind(s, j))
            d[k] = val
            j = _pj_skip_ws(s, j)
            j <= n || throw(ArgumentError("Invalid JSON: expected ',' or '}'"))
            if s[j] == '}'
                return (d, nextind(s, j))
            elseif s[j] == ','
                j = nextind(s, j)
            else
                throw(ArgumentError("Invalid JSON: unexpected char '$(s[j])' in object"))
            end
        end
    elseif c == '['
        arr = Any[]
        j = _pj_skip_ws(s, nextind(s, i))
        if j <= n && s[j] == ']'
            return (arr, nextind(s, j))
        end
        while true
            val, j = _pj_parse_value(s, j)
            push!(arr, val)
            j = _pj_skip_ws(s, j)
            j <= n || throw(ArgumentError("Invalid JSON: expected ',' or ']'"))
            if s[j] == ']'
                return (arr, nextind(s, j))
            elseif s[j] == ','
                j = nextind(s, j)
            else
                throw(ArgumentError("Invalid JSON: unexpected char '$(s[j])' in array"))
            end
        end
    elseif c == 't' && startswith(SubString(s, i), "true")
        return (true, i + 4)
    elseif c == 'f' && startswith(SubString(s, i), "false")
        return (false, i + 5)
    elseif c == 'n' && startswith(SubString(s, i), "null")
        return (nothing, i + 4)
    else
        j = i
        while j <= n && s[j] in "0123456789+-.eE"
            j = nextind(s, j)
        end
        j == i && throw(ArgumentError("Invalid JSON token at index $i"))
        raw = SubString(s, i, prevind(s, j))
        v = parse(Float64, raw)
        return (v, j)
    end
end

"""
    _parse_plot_json(s) -> Any

Lightweight RFC 8259 JSON parser (arrays, objects, strings, numbers, bools, `null`).
"""
function _parse_plot_json(s::AbstractString)
    val, j = _pj_parse_value(s, firstindex(s))
    j = _pj_skip_ws(s, j)
    j <= lastindex(s) && throw(ArgumentError("Trailing JSON tokens at index $j"))
    return val
end

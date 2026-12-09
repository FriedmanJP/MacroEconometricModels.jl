# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Dependency-free strict JSON, RFC-4180 CSV, SVG XML, and stdout-capture
# helpers included by `test/harness/contracts.jl`. Plain definitions only.

_skip_ws(s::AbstractString, i::Int) =
    (while i <= lastindex(s) && isspace(s[i]); i = nextind(s, i); end; i)

function _json_expect(s::AbstractString, i::Int, tok::AbstractString)
    j = i
    for tc in tok
        (j <= lastindex(s) && s[j] == tc) || error("expected '$tok' at index $i")
        j = nextind(s, j)
    end
    return j
end

function _json_parse_string(s::AbstractString, i::Int)
    io = IOBuffer()
    j = nextind(s, i)
    while j <= lastindex(s)
        c = s[j]
        if c == '"'
            return (String(take!(io)), nextind(s, j))
        elseif c == '\\'
            j = nextind(s, j)
            j <= lastindex(s) || error("dangling JSON escape")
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
                    j <= lastindex(s) || error("bad \\u escape")
                    hexs *= s[j]
                end
                write(io, Char(parse(UInt16, hexs; base=16)))
            else
                error("invalid JSON escape \\$e")
            end
            j = nextind(s, j)
        elseif c < ' '
            error("unescaped control character in JSON string")
        else
            write(io, c)
            j = nextind(s, j)
        end
    end
    error("unterminated JSON string")
end

function _json_parse_number(s::AbstractString, i::Int)
    start = i
    j = i
    j <= lastindex(s) && s[j] == '-' && (j = nextind(s, j))
    (j <= lastindex(s) && (s[j] == 'I' || s[j] == 'N')) &&
        error("bare Infinity/NaN is not valid JSON")
    while j <= lastindex(s)
        c = s[j]
        (('0' <= c <= '9') || c in ('.', 'e', 'E', '+', '-')) || break
        j = nextind(s, j)
    end
    return (parse(Float64, s[start:prevind(s, j)]), j)
end

function _json_parse_array(s::AbstractString, i::Int)
    arr = Any[]
    j = _skip_ws(s, nextind(s, i))
    if j <= lastindex(s) && s[j] == ']'
        return (arr, nextind(s, j))
    end
    while true
        v, j = _json_parse_value(s, j)
        push!(arr, v)
        j = _skip_ws(s, j)
        j <= lastindex(s) || error("unterminated JSON array")
        if s[j] == ','
            j = _skip_ws(s, nextind(s, j))
        elseif s[j] == ']'
            return (arr, nextind(s, j))
        else
            error("expected ',' or ']' in JSON array")
        end
    end
end

function _json_parse_object(s::AbstractString, i::Int)
    obj = Dict{String,Any}()
    seen = Set{String}()
    j = _skip_ws(s, nextind(s, i))
    if j <= lastindex(s) && s[j] == '}'
        return (obj, nextind(s, j))
    end
    while true
        j = _skip_ws(s, j)
        (j <= lastindex(s) && s[j] == '"') || error("expected JSON string key")
        key, j = _json_parse_string(s, j)
        key in seen && error("duplicate JSON key \"$key\"")
        push!(seen, key)
        j = _skip_ws(s, j)
        (j <= lastindex(s) && s[j] == ':') || error("expected ':' in JSON object")
        v, j = _json_parse_value(s, nextind(s, j))
        obj[key] = v
        j = _skip_ws(s, j)
        j <= lastindex(s) || error("unterminated JSON object")
        if s[j] == ','
            j = nextind(s, j)
        elseif s[j] == '}'
            return (obj, nextind(s, j))
        else
            error("expected ',' or '}' in JSON object")
        end
    end
end

function _json_parse_value(s::AbstractString, i::Int)
    i = _skip_ws(s, i)
    i <= lastindex(s) || error("unexpected end of JSON")
    c = s[i]
    if     c == '{'; return _json_parse_object(s, i)
    elseif c == '['; return _json_parse_array(s, i)
    elseif c == '"'; return _json_parse_string(s, i)
    elseif c == 't'; return (true, _json_expect(s, i, "true"))
    elseif c == 'f'; return (false, _json_expect(s, i, "false"))
    elseif c == 'n'; return (nothing, _json_expect(s, i, "null"))
    elseif c == '-' || ('0' <= c <= '9'); return _json_parse_number(s, i)
    elseif c == 'N' || c == 'I'; error("bare NaN/Infinity is not valid JSON")
    elseif c == 'u'; error("bare undefined is not valid JSON")
    else error("unexpected char '$c' in JSON")
    end
end

function _parse_strict_json(literal::AbstractString)
    val, pos = _json_parse_value(literal, firstindex(literal))
    pos = _skip_ws(literal, pos)
    pos <= lastindex(literal) && error("trailing JSON content at index $pos")
    return val
end

function _balance_brackets(s::AbstractString, start::Int)
    depth = 0
    in_str = false
    esc = false
    i = start
    n = lastindex(s)
    while i <= n
        c = s[i]
        if in_str
            if esc
                esc = false
            elseif c == '\\'
                esc = true
            elseif c == '"'
                in_str = false
            end
        elseif c == '"'
            in_str = true
        elseif c == '[' || c == '{'
            depth += 1
        elseif c == ']' || c == '}'
            depth -= 1
            depth == 0 && return i
        end
        i = nextind(s, i)
    end
    return 0
end

function _extract_json_blocks(html::AbstractString)
    out = Pair{String,String}[]
    for nm in ("data", "series", "bands", "refLines", "rowLabels", "colLabels")
        anchor = "const " * nm * " ="
        pos = firstindex(html)
        while true
            r = findnext(anchor, html, pos)
            r === nothing && break
            j = _skip_ws(html, nextind(html, last(r)))
            pos = j
            if j <= lastindex(html) && (html[j] == '[' || html[j] == '{')
                k = _balance_brackets(html, j)
                if k != 0
                    push!(out, nm => String(html[j:k]))
                    pos = nextind(html, k)
                end
            end
            pos > lastindex(html) && break
        end
    end
    return out
end

function _parse_rfc4180_csv(txt::AbstractString)::Vector{Vector{String}}
    records = Vector{String}[]
    isempty(txt) && return records
    row = String[]
    buf = IOBuffer()
    in_q = false
    i = firstindex(txt)
    n = lastindex(txt)
    while i <= n
        c = txt[i]
        if in_q
            if c == '"'
                nxt = nextind(txt, i)
                if nxt <= n && txt[nxt] == '"'
                    write(buf, '"')
                    i = nextind(txt, nxt)
                    continue
                else
                    in_q = false
                end
            else
                write(buf, c)
            end
        else
            if c == '"'
                in_q = true
            elseif c == ','
                push!(row, String(take!(buf)))
            elseif c == '\r'
                nxt = nextind(txt, i)
                nxt <= n && txt[nxt] == '\n' && (i = nxt)
                push!(row, String(take!(buf)))
                push!(records, row)
                row = String[]
            elseif c == '\n'
                push!(row, String(take!(buf)))
                push!(records, row)
                row = String[]
            else
                write(buf, c)
            end
        end
        i = nextind(txt, i)
    end
    if !isempty(row) || position(buf) > 0
        push!(row, String(take!(buf)))
        push!(records, row)
    end
    return records
end

function _assert_svg_xml_wellformed(svg::AbstractString)
    @test startswith(svg, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    @test occursin("<svg xmlns=\"http://www.w3.org/2000/svg\"", svg)
    @test endswith(rstrip(svg), "</svg>")
    @test !occursin(r"\bNaN\b", svg)
    @test !occursin(r"\bInfinity\b", svg)
    @test !occursin(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", svg)

    stack = String[]
    balanced = true
    i = firstindex(svg)
    n = lastindex(svg)
    while i <= n
        if svg[i] == '<'
            if startswith(@view(svg[i:end]), "<!--")
                r = findnext("-->", svg, i + 4)
                r === nothing && (balanced = false; break)
                i = nextind(svg, last(r))
                continue
            elseif startswith(@view(svg[i:end]), "<?")
                r = findnext("?>", svg, i + 2)
                r === nothing && (balanced = false; break)
                i = nextind(svg, last(r))
                continue
            end
            j = nextind(svg, i)
            q = '\0'
            while j <= n
                ch = svg[j]
                if q != '\0'
                    ch == q && (q = '\0')
                elseif ch == '"' || ch == '\''
                    q = ch
                elseif ch == '>'
                    break
                end
                j = nextind(svg, j)
            end
            j > n && (balanced = false; break)
            inner = strip(svg[nextind(svg, i):prevind(svg, j)])
            if startswith(inner, "/")
                tag = strip(inner[nextind(inner, firstindex(inner)):end])
                if isempty(stack) || pop!(stack) != tag
                    balanced = false
                    break
                end
            elseif !endswith(inner, "/")
                m = match(r"^([A-Za-z_][A-Za-z0-9_:-]*)", inner)
                if m === nothing
                    balanced = false
                    break
                end
                push!(stack, String(m.captures[1]))
            end
            i = nextind(svg, j)
        else
            i = nextind(svg, i)
        end
    end
    @test balanced && isempty(stack)
    return nothing
end

function _capture_stdout_bytes(f::Function)
    pipe = Pipe()
    Base.link_pipe!(pipe; reader_supports_async=true)
    reader = @async read(pipe.out)
    try
        redirect_stdout(pipe.in) do
            f()
        end
    finally
        close(pipe.in)
    end
    return fetch(reader)
end

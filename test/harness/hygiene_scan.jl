# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Static source scanners shared by harness/hygiene_lint.jl (docs/testrule.md).
# Plain definitions only; not a test entry point.

include(joinpath(@__DIR__, "tiers.jl"))   # EXCLUDED_DIRS

# Blank string-literal contents and drop comments (tracks """ blocks across lines).
# `keep_strings=true` keeps string contents (comments are still dropped).
function _scan_code(text::AbstractString; keep_strings::Bool=false)
    out = IOBuffer()
    cs = collect(String(text))
    n = length(cs)
    i = 1
    in_str = false
    in_triple = false
    in_block = 0          # #= ... =# nesting
    while i <= n
        c = cs[i]
        nxt = i < n ? cs[i + 1] : '\0'
        if in_block > 0
            if c == '=' && nxt == '#'
                in_block -= 1; i += 2
            elseif c == '#' && nxt == '='
                in_block += 1; i += 2
            else
                c == '\n' && write(out, '\n')
                i += 1
            end
        elseif in_triple
            if c == '"' && nxt == '"' && i + 2 <= n && cs[i + 2] == '"'
                keep_strings && write(out, "\"\"\"")
                in_triple = false; i += 3
            else
                (keep_strings || c == '\n') && write(out, c)
                i += 1
            end
        elseif in_str
            if c == '\\'
                keep_strings && write(out, c, nxt)
                i += 2
            elseif c == '"'
                keep_strings && write(out, c)
                in_str = false; i += 1
            else
                keep_strings && write(out, c)
                i += 1
            end
        elseif c == '#' && nxt == '='
            in_block += 1; i += 2
        elseif c == '#'
            while i <= n && cs[i] != '\n'
                i += 1
            end
        elseif c == '"' && nxt == '"' && i + 2 <= n && cs[i + 2] == '"'
            keep_strings && write(out, "\"\"\"")
            in_triple = true; i += 3
        elseif c == '"'
            # Char literal '"' (e.g. `'"'`) is not a string start.
            if i > 1 && cs[i - 1] == '\'' && nxt == '\''
                write(out, c); i += 1
            else
                keep_strings && write(out, c)
                in_str = true; i += 1
            end
        else
            write(out, c); i += 1
        end
    end
    return String(take!(out))
end

# Every `.jl` under `root` (relative `/` paths), optionally dropping the excluded dirs.
function _test_jl_files(root::AbstractString; include_excluded::Bool=false)
    files = String[]
    for (dir, _, fs) in walkdir(root)
        for f in fs
            endswith(f, ".jl") || continue
            rel = replace(relpath(joinpath(dir, f), root), '\\' => '/')
            (!include_excluded && first(split(rel, '/')) in EXCLUDED_DIRS) && continue
            push!(files, rel)
        end
    end
    return sort!(files)
end

# Files scanned for content rules: all in-suite files except the lint itself and the runner.
_content_scope(root) = filter(f -> !(f in ("runtests.jl", "harness/hygiene_lint.jl",
                                           "harness/hygiene_scan.jl")),
                              _test_jl_files(root))

_files_matching(root, rx::Regex; keep_strings::Bool=false) = sort!(String[
    f for f in _content_scope(root)
    if occursin(rx, _scan_code(read(joinpath(root, f), String); keep_strings))])

_oversize_files(root; limit::Int=800) = sort!(String[
    f for f in _content_scope(root)
    if countlines(joinpath(root, f)) > limit])

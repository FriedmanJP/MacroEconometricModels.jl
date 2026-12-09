#!/usr/bin/env julia
# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Mechanical docrule.md v2 linter for MacroEconometricModels.jl documentation
# and src/ docstrings (pure-Julia AST + Markdown gate, zero package load).
#
# Usage:
#   julia --project=docs docs/lint_docs.jl               # full check (wave ratchets active)
#   julia --project=docs docs/lint_docs.jl file.md ...   # strict zero-ratchet check on page(s)
#   julia --project=docs docs/lint_docs.jl --strict      # unratcheted full-corpus audit

const DOCS_DIR = @__DIR__
const SRCDOCS  = joinpath(DOCS_DIR, "src")
const PKGSRC   = normpath(joinpath(DOCS_DIR, "..", "src"))
const DOCRULE  = joinpath(DOCS_DIR, "docrule.md")

include(joinpath(DOCS_DIR, "lint_ratchet.jl"))

struct Violation
    file::String   # e.g. "docs/docrule.md", "docs/src/arima.md", "src/..."
    line::Int
    rule::String
    msg::String
end

# ----------------------------------------------------------------- page types

const LANDING_PAGES = Set(["index.md"])

const GUIDE_PAGES = Set([
    "getting_started.md",
    "choosing_a_model.md",
    "method_guide.md",
    "migration_v2.md",
    "dsge_migration_v2.md",
    "extending_blocks.md",
    "dsge_extensibility.md",
    "notation.md",
    "bibliography.md",
    "changelog.md",
    "citation.md",
])

const LINE_CAP_EXEMPT_GUIDES = Set(["bibliography.md", "changelog.md"])
const MIGRATION_PAGES = Set(["migration_v2.md", "dsge_migration_v2.md", "changelog.md"])
const GRAMMAR_PAGES = Set(["dsl_overview.md"])
const REFERENCE_PAGES = Set(["api.md"])

# Legacy-only KWDEFAULT allowlist — NEVER consulted on rewritten v2 pages.
const _LEGACY_KWDEFAULT_ALLOW = Set([
    ("forecast_evaluation.md", "loss"),
    ("io.md", "unit"),
])

function page_type(rel::String)
    startswith(rel, "api/") && return :reference
    rel in REFERENCE_PAGES  && return :reference
    rel in LANDING_PAGES    && return :landing
    rel in GUIDE_PAGES      && return :guide
    rel in GRAMMAR_PAGES    && return :grammar
    return :method
end

# ----------------------------------------------------------------- shared regexes

const TRADEMARK_RE = r"\b(Stata(?!\s+Journal)|EViews|MATLAB|Dynare|Gretl|OxMetrics|SPSS|RATS|pymrio)\b"
const TICKET_RE = r"\b(?:EV-\d+|T\d{3,}|audit\s+[A-Z]-\d+|(?:J13|DSL|INFRA|API|TEST|DOCS)-\d+)\b|\(#\d{2,4}\)|#\d{3,4}\b"
const VERSION_NOTE_RE = r"\b(?:Added|Introduced|New|Since|Changed)\s+in\s+v[01]\.\d+"i
const DOLLAR_MATH_RE = r"(?<!\$)\$(?!\$)[^$\n]+\$(?!\$)"
const COUNT_RE = r"\b\d+\s+(?:plot[- ]?dispatch|dispatches|result types|plottable|plot_result)\b|\bdispatch(?:es)?\s+on\s+\d+\b"i
const BAD_DOC_HEADING_RE = r"^(?:#\s+Keywords\s*$|#\s+Keyword\s+arguments\s*$|#\s+Example\s*$|#\s+Reference\s*$|\*\*References?\*\*|Fields:\s*$)"m

# ----------------------------------------------------------------- docrule.md self-check

function check_docrule!(V::Vector{Violation})
    if !isfile(DOCRULE)
        push!(V, Violation("docs/docrule.md", 1, "DOCRULE", "missing docs/docrule.md"))
        return
    end
    lines = readlines(DOCRULE)
    text = join(lines, "\n")
    if length(lines) >= 220
        push!(V, Violation("docs/docrule.md", length(lines), "DOCRULE",
            "docs/docrule.md has $(length(lines)) lines (must be < 220)"))
    end
    for r in 1:16
        if !occursin(Regex("^###\\s+R$(r)\\b", "m"), text)
            push!(V, Violation("docs/docrule.md", 1, "DOCRULE",
                "docs/docrule.md missing numbered rule `### R$(r)`"))
        end
    end
    for companion in ("apirule.md", "plotrule.md", "diagnosticrule.md", "testrule.md")
        if !occursin(companion, text)
            push!(V, Violation("docs/docrule.md", 1, "DOCRULE",
                "docs/docrule.md must cross-link `docs/$(companion)`"))
        end
    end
    for (ln, l) in enumerate(lines)
        m_tm = match(TRADEMARK_RE, l)
        if m_tm !== nothing
            push!(V, Violation("docs/docrule.md", ln, "DOCRULE",
                "third-party software trademark `$(m_tm.match)` forbidden in docs/docrule.md"))
        end
    end
end

# ----------------------------------------------------------------- markdown block parsing

struct CodeBlock
    kind::Symbol   # :setup | :example | :eval | :docs | :autodocs | :math | :raw | :julia | :other
    name::String
    startline::Int
    endline::Int
    lines::Vector{Tuple{Int,String}}
end

function parse_code_blocks(text_lines::Vector{String})
    blocks = CodeBlock[]
    i = 1
    n = length(text_lines)
    while i <= n
        t = strip(text_lines[i])
        if startswith(t, "```")
            header = strip(t[4:end])
            kind = :other
            name = ""
            m_se = match(r"^@(setup|example)(?:\s+(\S+))?$", header)
            if m_se !== nothing
                kind = m_se.captures[1] == "setup" ? :setup : :example
                name = m_se.captures[2] === nothing ? "" : String(m_se.captures[2])
            elseif header == "@eval"
                kind = :eval
            elseif header == "@docs"
                kind = :docs
            elseif header == "@autodocs"
                kind = :autodocs
            elseif header == "math"
                kind = :math
            elseif startswith(header, "@raw")
                kind = :raw
            elseif header == "julia"
                kind = :julia
            end
            start = i
            body = Tuple{Int,String}[]
            i += 1
            while i <= n && !occursin(r"^\s*```\s*$", text_lines[i])
                push!(body, (i, text_lines[i]))
                i += 1
            end
            endline = min(i, n)
            push!(blocks, CodeBlock(kind, name, start, endline, body))
        end
        i += 1
    end
    return blocks
end

function fenced_line_set(blocks::Vector{CodeBlock})
    s = Set{Int}()
    for b in blocks
        for ln in b.startline:b.endline
            push!(s, ln)
        end
    end
    return s
end

# ----------------------------------------------------------------- markdown checks

function check_markdown_baseline!(V::Vector{Violation}, rel::String,
                                  lines::Vector{String}, blocks::Vector{CodeBlock},
                                  srcdefaults::Dict{String,Set{String}},
                                  is_legacy::Bool)
    fpath = "docs/src/" * rel
    pt = page_type(rel)
    fenced = fenced_line_set(blocks)

    # [H1_ANCHOR] & [H4_BAN]
    h1_lines = Int[]
    for (ln, l) in enumerate(lines)
        ln in fenced && continue
        if occursin(r"^#\s+\S", l)
            push!(h1_lines, ln)
        elseif pt !== :reference && occursin(r"^####+\s+\S", l)
            push!(V, Violation(fpath, ln, "H4_BAN",
                "H4+ heading forbidden on narrative pages (R2) — flatten to H3 or bold"))
        end
    end
    if isempty(h1_lines)
        push!(V, Violation(fpath, 1, "H1_ANCHOR", "page missing H1 title with `(@id ...)` (R2)"))
    elseif length(h1_lines) > 1
        push!(V, Violation(fpath, h1_lines[2], "H1_ANCHOR",
            "multiple H1 headings on lines $(join(h1_lines, ", ")) (R2)"))
    elseif !occursin(r"\(@id\s+[A-Za-z0-9_\-\.]+\)", lines[h1_lines[1]])
        push!(V, Violation(fpath, h1_lines[1], "H1_ANCHOR",
            "H1 heading missing explicit `(@id slug)` anchor (R2)"))
    end

    # [AUTODOCS_PRIVATE] & [NARRATIVE_DOCS]
    for b in blocks
        if b.kind === :autodocs
            has_priv_false = any(p -> occursin(r"^\s*Private\s*=\s*false\b", p[2]), b.lines)
            if !has_priv_false
                push!(V, Violation(fpath, b.startline, "AUTODOCS_PRIVATE",
                    "`@autodocs` block missing `Private = false` (R15)"))
            end
        elseif b.kind === :docs && pt !== :reference
            push!(V, Violation(fpath, b.startline, "NARRATIVE_DOCS",
                "`@docs` block forbidden on narrative page — move to docs/src/api/<pillar>.md (R15)"))
        end
    end

    # [GROUP]
    groups = String[]
    for b in blocks
        if (b.kind === :setup || b.kind === :example) && !isempty(b.name)
            push!(groups, b.name)
        end
    end
    ug = unique(groups)
    if length(ug) > 1
        push!(V, Violation(fpath, 1, "GROUP",
            "multiple @setup/@example groups: $(join(ug, ", ")) (R8: one group per page)"))
    end

    # [PRINTLN] & [PLACEHOLDER]
    for b in blocks
        for (ln, l) in b.lines
            if b.kind === :example && !occursin(r"#\s*lint:\s*ignore", l) &&
               occursin(r"\bprintln\s*\(", l)
                push!(V, Violation(fpath, ln, "PRINTLN",
                    "`println` inside `@example` — use `report()` or field access (R8)"))
            end
            if occursin(r"\b(?:TODO|FIXME|XXX)\b", l) || occursin(r"^\s*\.\.\.\s*$", l)
                push!(V, Violation(fpath, ln, "PLACEHOLDER",
                    "placeholder token inside fenced block (R8)"))
            end
        end
    end

    # [COUNT]
    eval_lines = Set{Int}()
    for b in blocks
        b.kind === :eval || continue
        for ln in b.startline:b.endline
            push!(eval_lines, ln)
        end
    end
    for (ln, l) in enumerate(lines)
        ln in eval_lines && continue
        if occursin(COUNT_RE, l)
            push!(V, Violation(fpath, ln, "COUNT",
                "hard-coded plot-dispatch/result-type count outside `@eval` (R5)"))
        end
    end

    # [PLOT_ASSET]
    for (ln, l) in enumerate(lines)
        for rx in (r"src=\"([^\"]*assets/plots/[^\"]+)\"", r"!\[[^\]]*\]\(([^)]*assets/plots/[^)]+)\)")
            for m in eachmatch(rx, l)
                base = replace(m.captures[1], r".*assets/plots/" => "")
                if !isfile(joinpath(SRCDOCS, "assets", "plots", base))
                    push!(V, Violation(fpath, ln, "PLOT_ASSET",
                        "embedded plot asset `assets/plots/$base` not found on disk (R10)"))
                end
            end
        end
    end

    # [KWDEFAULT]
    check_kwdefaults!(V, rel, fpath, lines, srcdefaults, is_legacy)
end

const METHOD_SKELETON = [
    "Syntax",
    "Quick Start",
    "Specification & Usage",
    "Options",
    "Stored Results",
    "Methods & Formulas",
    "References",
]

const GRAMMAR_SKELETON = [
    "Syntax",
    "Declarations",
    "Pipeline & Lowering Contract",
    "Diagnostics & Example",
    "References",
]

function check_markdown_v2_strict!(V::Vector{Violation}, rel::String,
                                   lines::Vector{String}, blocks::Vector{CodeBlock})
    fpath = "docs/src/" * rel
    pt = page_type(rel)
    pt === :reference && return
    fenced = fenced_line_set(blocks)

    # [LINE_CAP] (R3)
    if !(pt === :guide && rel in LINE_CAP_EXEMPT_GUIDES) && length(lines) > 450
        push!(V, Violation(fpath, length(lines), "LINE_CAP",
            "page has $(length(lines)) lines (exceeds 450-line cap, R3)"))
    end

    # [SKELETON_V2] (R4, R6, R7)
    h2s = Tuple{Int,String}[]
    for (ln, l) in enumerate(lines)
        ln in fenced && continue
        m = match(r"^##\s+(.+?)\s*$", l)
        m !== nothing && push!(h2s, (ln, replace(strip(m.captures[1]), r"\s*\(@id\s+[^)]+\)\s*$" => "")))
    end
    if pt === :method || pt === :grammar
        req = pt === :method ? METHOD_SKELETON : GRAMMAR_SKELETON
        prev_idx = 0
        for sec in req
            idx = findfirst(p -> lowercase(p[2]) == lowercase(sec), h2s)
            if idx === nothing
                push!(V, Violation(fpath, 1, "SKELETON_V2",
                    "$(pt) page missing required `## $sec` section ($(pt === :method ? "R6" : "R7"))"))
            elseif idx < prev_idx
                push!(V, Violation(fpath, h2s[idx][1], "SKELETON_V2",
                    "`## $sec` appears out of canonical skeleton order ($(pt === :method ? "R6" : "R7"))"))
            else
                prev_idx = idx
            end
        end
        ref_idx = findfirst(p -> lowercase(p[2]) == "references", h2s)
        if ref_idx !== nothing && ref_idx < length(h2s)
            push!(V, Violation(fpath, h2s[ref_idx + 1][1], "SKELETON_V2",
                "section `## $(h2s[ref_idx + 1][2])` bolted after terminal `## References` (R4)"))
        end
    end

    # [STATIC_REPORT] (R8)
    for b in blocks
        b.kind === :julia || continue
        for (ln, l) in b.lines
            if occursin(r"\breport\s*\(", l) && !occursin(r"#\s*lint:\s*ignore", l)
                push!(V, Violation(fpath, ln, "STATIC_REPORT",
                    "`report()` inside static ```julia block — convert to runnable `@example` (R8)"))
            end
        end
    end

    # [MATH_WHERE] (R9)
    if pt === :method || pt === :grammar
        n = length(lines)
        for b in blocks
            b.kind === :math || continue
            j = b.endline + 1
            while j <= n && isempty(strip(lines[j]))
                j += 1
            end
            j <= n && strip(lines[j]) == "```math" && continue  # chained math blocks
            if j > n || !occursin(r"^(?:where:?|\*\*where\*\*:?|\*where\*:?|Where:?)\b", strip(lines[j]))
                push!(V, Violation(fpath, b.startline, "MATH_WHERE",
                    "display ```math block not followed by a `where:` symbol definition list (R9)"))
            end
        end
    end

    # [PAGE_MATH], [PAGE_TRADEMARK], [PAGE_TICKET], [VERSION_NOTE]
    ref_line = typemax(Int)
    for (ln, title) in h2s
        if lowercase(title) == "references"
            ref_line = ln
            break
        end
    end
    for (ln, l) in enumerate(lines)
        ln in fenced && continue
        stripped = replace(l, r"`[^`\n]*`" => "")
        if occursin(DOLLAR_MATH_RE, stripped)
            push!(V, Violation(fpath, ln, "PAGE_MATH",
                "bare `\$...\$` math syntax forbidden — use Documenter ``...`` or ```math (R9)"))
        end
        if ln < ref_line && rel != "bibliography.md"
            tm_target = (rel in MIGRATION_PAGES) ? stripped : l
            m_tm = match(TRADEMARK_RE, tm_target)
            if m_tm !== nothing
                push!(V, Violation(fpath, ln, "PAGE_TRADEMARK",
                    "third-party software trademark `$(m_tm.match)` outside `## References` (R5)"))
            end
        end
        m_tkt = match(TICKET_RE, stripped)
        if m_tkt !== nothing
            push!(V, Violation(fpath, ln, "PAGE_TICKET",
                "internal ticket/audit ID `$(m_tkt.match)` leaked into documentation (R5)"))
        end
        if !(rel in MIGRATION_PAGES)
            m_ver = match(VERSION_NOTE_RE, stripped)
            if m_ver !== nothing
                push!(V, Violation(fpath, ln, "VERSION_NOTE",
                    "historical version note `$(m_ver.match)` belongs only in changelog.md (R5)"))
            end
        end
    end

    # [DUP_FIGURE] & [NO_IFRAME] (R10)
    seen_figs = Dict{String,Int}()
    for (ln, l) in enumerate(lines)
        if occursin(r"<iframe\b[^>]*assets/plots/", l)
            push!(V, Violation(fpath, ln, "NO_IFRAME",
                "legacy `<iframe>` plot embed forbidden on v2 pages — use native PX `.plot-frame` SVGs (R10)"))
        end
        for rx in (r"src=\"([^\"]*assets/plots/[^\"]+)\"", r"!\[[^\]]*\]\(([^)]*assets/plots/[^)]+)\)")
            for m in eachmatch(rx, l)
                base = replace(m.captures[1], r".*assets/plots/" => "")
                # Pair light `foo.svg` and dark `foo_dark.svg` cleanly as distinct dark/light variants;
                # duplicate exact asset filenames on one page are forbidden.
                if haskey(seen_figs, base)
                    push!(V, Violation(fpath, ln, "DUP_FIGURE",
                        "duplicate figure embed `assets/plots/$base` (first seen at line $(seen_figs[base]), R10)"))
                else
                    seen_figs[base] = ln
                end
            end
        end
    end
end

# ----------------------------------------------------------------- KWDEFAULT check

const LIT_RE = r"\b([A-Za-z_][A-Za-z0-9_]*)\s*::\s*[A-Za-z0-9_.{}<:, \}]+?\s*=\s*(:[A-Za-z_][A-Za-z0-9_]*|true|false|nothing|-?\d+\.?\d*(?:[eE]-?\d+)?|\"[^\"]*\")"
const ROW_RE = r"^\|\s*`([A-Za-z_][A-Za-z0-9_]*)`\s*\|[^|]*\|\s*`([^`|]+)`\s*\|"

function is_simple_literal(s::AbstractString)
    s = strip(s)
    (startswith(s, ":") && occursin(r"^:[A-Za-z_][A-Za-z0-9_]*$", s)) && return true
    (s in ("true", "false", "nothing")) && return true
    (startswith(s, "\"") && endswith(s, "\"")) && return true
    tryparse(Int, s) !== nothing && return true
    tryparse(Float64, s) !== nothing && return true
    return false
end

function normalize_literal(s::AbstractString)
    s = strip(s)
    if startswith(s, ":") || s == "true" || s == "false" || s == "nothing" ||
       (startswith(s, "\"") && endswith(s, "\""))
        return String(s)
    end
    v = tryparse(Int, s)
    v !== nothing && return string(v)
    f = tryparse(Float64, s)
    f !== nothing && return string(f)
    return String(s)
end

function harvest_src_defaults()
    d = Dict{String,Set{String}}()
    for (root, _, files) in walkdir(PKGSRC), f in files
        endswith(f, ".jl") || continue
        text = read(joinpath(root, f), String)
        for m in eachmatch(LIT_RE, text)
            kw = m.captures[1]
            push!(get!(d, kw, Set{String}()), normalize_literal(m.captures[2]))
        end
    end
    return d
end

function check_kwdefaults!(V::Vector{Violation}, rel::String, fpath::String,
                           lines::Vector{String}, srcdefaults::Dict{String,Set{String}},
                           is_legacy::Bool)
    for (ln, l) in enumerate(lines)
        m = match(ROW_RE, l)
        m === nothing && continue
        kw = m.captures[1]
        is_legacy && ((rel, kw) in _LEGACY_KWDEFAULT_ALLOW) && continue
        is_simple_literal(m.captures[2]) || continue
        docdef = normalize_literal(m.captures[2])
        haskey(srcdefaults, kw) || continue
        srcset = srcdefaults[kw]
        length(srcset) == 1 || continue
        srcdef = first(srcset)
        samecat = (startswith(docdef, ":") == startswith(srcdef, ":")) &&
                  ((docdef in ("true", "false", "nothing")) == (srcdef in ("true", "false", "nothing")))
        samecat || continue
        if docdef != srcdef
            push!(V, Violation(fpath, ln, "KWDEFAULT",
                "`$kw` default `$(m.captures[2])` ≠ source default `$srcdef` (R6)"))
        end
    end
end

# ----------------------------------------------------------------- src/ AST docstring audit

struct DocEntry
    file::String
    line::Int
    sym::Symbol
    text::String
    in_presets::Bool
end

struct SrcASTSummary
    exports::Set{Symbol}
    publics::Set{Symbol}
    preset_exports::Set{Symbol}
    reexports::Set{Symbol}
    docs::Dict{Symbol,Vector{DocEntry}}
    preset_docs::Dict{Symbol,Vector{DocEntry}}
    all_doc_entries::Vector{DocEntry}
    struct_fields::Dict{Symbol,Tuple{String,Int,Vector{Symbol}}}
    func_kwargs::Dict{Symbol,Tuple{String,Int,Set{Symbol}}}
end

function _ast_target_sym(ex)
    if ex isa Symbol
        return ex
    elseif ex isa Expr
        if ex.head === :macro && !isempty(ex.args)
            s = _ast_target_sym(ex.args[1])
            return s === nothing ? nothing : Symbol("@", s)
        elseif ex.head in (:function, :(=), :where, :(::), :call, :curly, :(<:), :const, :abstract) && !isempty(ex.args)
            return _ast_target_sym(ex.args[1])
        elseif ex.head in (:struct, :module) && length(ex.args) >= 2
            return _ast_target_sym(ex.args[2])
        elseif ex.head === :(.) && length(ex.args) >= 2
            q = ex.args[2]
            return q isa QuoteNode ? q.value : _ast_target_sym(q)
        elseif ex.head === :macrocall && !isempty(ex.args) &&
               ex.args[1] in (Symbol("@enum"), Symbol("@kwdef")) && length(ex.args) >= 3
            return _ast_target_sym(ex.args[3])
        end
    end
    return nothing
end

function _ast_doc_text(ex)
    ex isa String && return ex
    if ex isa Expr && ex.head === :string
        return join([a isa String ? a : "" for a in ex.args], "")
    end
    return ""
end

function _ast_extract_struct_fields(body)
    flds = Symbol[]
    (body isa Expr && body.head === :block) || return flds
    for stmt in body.args
        stmt isa LineNumberNode && continue
        if stmt isa Symbol
            push!(flds, stmt)
        elseif stmt isa Expr
            if stmt.head === :(::) && stmt.args[1] isa Symbol
                push!(flds, stmt.args[1])
            elseif stmt.head === :(=) && !isempty(stmt.args)
                lhs = stmt.args[1]
                if lhs isa Symbol
                    push!(flds, lhs)
                elseif lhs isa Expr && lhs.head === :(::) && lhs.args[1] isa Symbol
                    push!(flds, lhs.args[1])
                end
            elseif stmt.head === :const && !isempty(stmt.args)
                c = stmt.args[1]
                if c isa Symbol
                    push!(flds, c)
                elseif c isa Expr && c.head === :(::) && c.args[1] isa Symbol
                    push!(flds, c.args[1])
                end
            end
        end
    end
    return flds
end

function _ast_unwrap_call(ex)
    while ex isa Expr && ex.head in (:where, :(::))
        ex = ex.args[1]
    end
    return ex
end

function _ast_has_internal_arg_type(call_ex)
    (call_ex isa Expr && call_ex.head === :call) || return false
    for a in call_ex.args[2:end]
        a isa Expr && a.head === :parameters && continue
        occursin(r"::\s*_[A-Za-z]", string(a)) && return true
    end
    return false
end

function _ast_extract_call_kwargs(call_ex)
    kws = Symbol[]
    (call_ex isa Expr && call_ex.head === :call) || return kws
    for a in call_ex.args[2:end]
        if a isa Expr && a.head === :parameters
            for kw in a.args
                kw isa Expr && kw.head === :(...) && continue
                k = kw isa Symbol ? kw :
                    (kw isa Expr && kw.head in (:kw, :(=), :(::)) ? _ast_target_sym(kw.args[1]) : nothing)
                k !== nothing && !startswith(String(k), "_") && push!(kws, k)
            end
        end
    end
    return kws
end

function _collect_reexports!(reexports::Set{Symbol}, ex)
    ex isa Expr || return
    if ex.head === :using
        for arg in ex.args
            if arg isa Expr && arg.head === :(:) && length(arg.args) >= 2
                for sym_ex in arg.args[2:end]
                    if sym_ex isa Expr && sym_ex.head === :(.) && !isempty(sym_ex.args)
                        push!(reexports, sym_ex.args[end])
                    elseif sym_ex isa Symbol
                        push!(reexports, sym_ex)
                    end
                end
            end
        end
    end
    for a in ex.args
        _collect_reexports!(reexports, a)
    end
end

function scan_src_ast()::SrcASTSummary
    exports = Set{Symbol}()
    publics = Set{Symbol}()
    preset_exports = Set{Symbol}()
    reexports = Set{Symbol}()
    docs = Dict{Symbol,Vector{DocEntry}}()
    preset_docs = Dict{Symbol,Vector{DocEntry}}()
    all_entries = DocEntry[]
    struct_fields = Dict{Symbol,Tuple{String,Int,Vector{Symbol}}}()
    func_kwargs = Dict{Symbol,Tuple{String,Int,Set{Symbol}}}()

    main_file = joinpath(PKGSRC, "MacroEconometricModels.jl")
    if isfile(main_file)
        _collect_reexports!(reexports, Meta.parseall(read(main_file, String); filename=main_file))
    end

    function walk(ex, relfile::String, in_pre::Bool, cur_line::Int)
        ex isa Expr || return
        if ex.head === :module && length(ex.args) >= 3
            ex.args[2] === :X13 && return
            walk(ex.args[3], relfile, in_pre || ex.args[2] === :Presets, cur_line)
            return
        elseif ex.head === :export
            t = in_pre ? preset_exports : exports
            for a in ex.args
                a isa Symbol && push!(t, a)
            end
            return
        elseif ex.head === :public && !in_pre
            for a in ex.args
                a isa Symbol && push!(publics, a)
            end
            return
        elseif ex.head === :macrocall && length(ex.args) >= 4 &&
               (ex.args[1] === GlobalRef(Core, Symbol("@doc")) || ex.args[1] === Symbol("@doc"))
            lno = ex.args[2] isa LineNumberNode ? ex.args[2].line : cur_line
            ts = _ast_target_sym(ex.args[4])
            txt = _ast_doc_text(ex.args[3])
            if ts !== nothing
                de = DocEntry(relfile, lno, ts, txt, in_pre)
                push!(all_entries, de)
                bucket = (in_pre && ts !== :Presets) ? preset_docs : docs
                push!(get!(bucket, ts, DocEntry[]), de)
            end
            walk(ex.args[4], relfile, in_pre, lno)
            return
        elseif ex.head === :struct && length(ex.args) >= 3
            sname = _ast_target_sym(ex.args[2])
            if sname !== nothing
                flds = _ast_extract_struct_fields(ex.args[3])
                !isempty(flds) && (struct_fields[sname] = (relfile, cur_line, flds))
            end
            return
        elseif ex.head in (:function, :(=)) && length(ex.args) >= 1
            cex = _ast_unwrap_call(ex.args[1])
            if cex isa Expr && cex.head === :call && !_ast_has_internal_arg_type(cex)
                fname = _ast_target_sym(cex.args[1])
                if fname !== nothing && !(cex.args[1] isa Expr && cex.args[1].head === :(.))
                    kws = _ast_extract_call_kwargs(cex)
                    if !isempty(kws)
                        entry = get!(func_kwargs, fname, (relfile, cur_line, Set{Symbol}()))
                        union!(entry[3], kws)
                    end
                end
            end
            return
        end
        ln = cur_line
        for a in ex.args
            if a isa LineNumberNode
                ln = a.line
            else
                walk(a, relfile, in_pre, ln)
            end
        end
    end

    for (root, _, files) in walkdir(PKGSRC), f in files
        endswith(f, ".jl") || continue
        fullp = joinpath(root, f)
        relfile = "src/" * relpath(fullp, PKGSRC)
        in_pre = occursin("structural/presets/", relfile)
        ast = Meta.parseall(read(fullp, String); filename=fullp)
        walk(ast, relfile, in_pre, 1)
    end

    return SrcASTSummary(exports, publics, preset_exports, reexports,
                         docs, preset_docs, all_entries, struct_fields, func_kwargs)
end

function check_src_docstrings!(V::Vector{Violation}, ast::SrcASTSummary;
                               strict_mode::Bool=false)
    top_pub = union(ast.exports, ast.publics)
    all_pub = union(top_pub, ast.preset_exports)

    # 1. [DOC_DETACHED] — zero ratchet (R12)
    for de in ast.all_doc_entries
        startswith(String(de.sym), "_") || continue
        firstline = isempty(strip(de.text)) ? "" : first(split(lstrip(de.text, '\n'), "\n"))
        m = match(r"^    (@?[A-Za-z_][A-Za-z0-9_!]*)\s*(?:\(|\{|$)", firstline)
        if m !== nothing
            hdr = Symbol(m.captures[1])
            if hdr in all_pub
                push!(V, Violation(de.file, de.line, "DOC_DETACHED",
                    "docstring for public `$hdr` detached onto private helper `$(de.sym)` (R12)"))
            end
        end
    end

    # 2. [DOC_ATTACHED], [DOC_MATH], [DOC_TRADEMARK], [DOC_TICKET] — zero ratchet
    # 3. [DOC_STUB], [DOC_HEADINGS], [DOC_FIELDS], [DOC_KWARGS] — DOCS-05 wave ratchet
    docs05_violating = Set{Symbol}()

    function audit_symbol(s::Symbol, entries::Vector{DocEntry})
        s in ast.reexports && return
        if isempty(entries)
            push!(V, Violation("src/exports.jl", 1, "DOC_ATTACHED",
                "public symbol `$s` has no attached docstring (R12)"))
            return
        end
        first_e = entries[1]
        full = join([e.text for e in entries], "\n\n")

        # Zero-ratchet hygiene gates per entry
        for e in entries
            nocode = replace(e.text, r"```[\s\S]*?```" => "", r"`[^`\n]*`" => "")
            lines = split(nocode, "\n")
            ref_idx = findfirst(l -> occursin(r"^(?:#+\s*References?|\*\*References?\*\*)"i, strip(l)), lines)
            prose = join(ref_idx === nothing ? lines : lines[1:(ref_idx - 1)], "\n")
            if occursin(DOLLAR_MATH_RE, prose)
                push!(V, Violation(e.file, e.line, "DOC_MATH",
                    "docstring for `$s` uses `\$...\$` math — use ``...`` or ```math (R9)"))
            end
            m_tm = match(TRADEMARK_RE, prose)
            if m_tm !== nothing
                push!(V, Violation(e.file, e.line, "DOC_TRADEMARK",
                    "docstring for `$s` leaks third-party trademark `$(m_tm.match)` outside `# References` (R5)"))
            end
            m_tkt = match(TICKET_RE, nocode)
            if m_tkt !== nothing
                push!(V, Violation(e.file, e.line, "DOC_TICKET",
                    "docstring for `$s` leaks internal ticket/audit ID `$(m_tkt.match)` (R5)"))
            end
        end

        # DOCS-05 wave-ratcheted constitution gates
        sym_v = Violation[]
        if count(!isempty ∘ strip, split(full, "\n")) < 4
            push!(sym_v, Violation(first_e.file, first_e.line, "DOC_STUB",
                "docstring for `$s` is a stub (< 4 non-empty lines, R12)"))
        end
        m_hd = match(BAD_DOC_HEADING_RE, full)
        if m_hd !== nothing
            push!(sym_v, Violation(first_e.file, first_e.line, "DOC_HEADINGS",
                "docstring for `$s` uses non-canonical heading `$(strip(m_hd.match))` (R13/R14)"))
        end
        if haskey(ast.struct_fields, s)
            sfile, sline, flds = ast.struct_fields[s]
            if !occursin(r"^#+\s*Fields\b"m, full)
                push!(sym_v, Violation(sfile, sline, "DOC_FIELDS",
                    "non-empty struct `$s` docstring missing `# Fields` section (R14)"))
            else
                missing_f = [f for f in flds if f !== :manifest && !occursin(Regex("`$(f)`|\\b$(f)\\b"), full)]
                if !isempty(missing_f)
                    push!(sym_v, Violation(sfile, sline, "DOC_FIELDS",
                        "struct `$s` docstring omits field(s): $(join(missing_f, ", ")) (R14)"))
                end
            end
        end
        if haskey(ast.func_kwargs, s)
            ffile, fline, kws = ast.func_kwargs[s]
            missing_kw = sort([k for k in kws if !occursin(Regex("`$(k)\\b"), full)])
            if !isempty(missing_kw)
                push!(sym_v, Violation(ffile, fline, "DOC_KWARGS",
                    "function `$s` docstring omits keyword(s): $(join(missing_kw, ", ")) (R13)"))
            end
        end

        if !isempty(sym_v)
            push!(docs05_violating, s)
            if strict_mode || !(s in _DOCS05_PENDING_DOCSTRING_SYMBOLS)
                append!(V, sym_v)
            end
        end
    end

    for s in sort(collect(top_pub))
        audit_symbol(s, get(ast.docs, s, DocEntry[]))
    end
    for s in sort(collect(ast.preset_exports))
        audit_symbol(s, get(ast.preset_docs, s, DocEntry[]))
    end

    # Bidirectional ratchet check: flag stale entries in _DOCS05_PENDING_DOCSTRING_SYMBOLS
    if !strict_mode
        for s in sort(collect(_DOCS05_PENDING_DOCSTRING_SYMBOLS))
            if !(s in all_pub) || !(s in docs05_violating)
                push!(V, Violation("docs/lint_ratchet.jl", 1, "RATCHET_STALE",
                    "symbol `$s` in `_DOCS05_PENDING_DOCSTRING_SYMBOLS` is clean or removed — shrink ratchet"))
            end
        end
    end
    return docs05_violating
end

# ----------------------------------------------------------------- driver

function collect_pages()
    pages = String[]
    for (root, _, files) in walkdir(SRCDOCS), f in files
        endswith(f, ".md") || continue
        push!(pages, relpath(joinpath(root, f), SRCDOCS))
    end
    return sort(pages)
end

function run_lint(args::Vector{String}=String[])
    strict_mode = any(a -> a == "--strict", args)
    page_args = filter(a -> !startswith(a, "--"), args)
    targeted = !isempty(page_args)

    pages = targeted ?
        [startswith(a, "docs/src/") ? a[(length("docs/src/") + 1):end] :
         (startswith(a, SRCDOCS) ? relpath(a, SRCDOCS) : a) for a in page_args] :
        collect_pages()

    srcdefaults = harvest_src_defaults()
    V = Violation[]

    !targeted && check_docrule!(V)

    pending_pages_violating = Set{String}()
    for rel in pages
        fullp = joinpath(SRCDOCS, rel)
        if !isfile(fullp)
            push!(V, Violation("docs/src/" * rel, 1, "FILE", "file not found"))
            continue
        end
        lines = readlines(fullp)
        blocks = parse_code_blocks(lines)
        is_legacy = !strict_mode && !targeted && (rel in _PENDING_NARRATIVE_REWRITE_PAGES)

        check_markdown_baseline!(V, rel, lines, blocks, srcdefaults, is_legacy)

        v2_v = Violation[]
        check_markdown_v2_strict!(v2_v, rel, lines, blocks)
        if !isempty(v2_v)
            push!(pending_pages_violating, rel)
            if !is_legacy
                append!(V, v2_v)
            end
        end
    end

    # Bidirectional ratchet check on _PENDING_NARRATIVE_REWRITE_PAGES
    if !targeted && !strict_mode
        disk_set = Set(pages)
        for rel in sort(collect(_PENDING_NARRATIVE_REWRITE_PAGES))
            if !(rel in disk_set) || !(rel in pending_pages_violating)
                push!(V, Violation("docs/lint_ratchet.jl", 1, "RATCHET_STALE",
                    "page `$rel` in `_PENDING_NARRATIVE_REWRITE_PAGES` is clean or removed — shrink ratchet"))
            end
        end
    end

    if !targeted
        ast = scan_src_ast()
        check_src_docstrings!(V, ast; strict_mode=strict_mode)
    end

    sort!(V, by = v -> (v.file, v.line, v.rule))
    return V, pages
end

function main(args)
    t0 = time()
    strict_mode = any(a -> a == "--strict", args)
    V, pages = run_lint(args)
    if strict_mode
        by_rule = Dict{String,Int}()
        for v in V
            by_rule[v.rule] = get(by_rule, v.rule, 0) + 1
        end
        println("lint_docs (--strict backlog audit): $(length(pages)) pages, $(length(V)) total violation(s) in $(round(time() - t0; digits=2))s")
        for (rule, cnt) in sort(collect(by_rule))
            println("  [$(rule)]: $(cnt)")
        end
        exit(isempty(V) ? 0 : 1)
    end
    for v in V
        println("$(v.file):$(v.line) [$(v.rule)] $(v.msg)")
    end
    println("\nlint_docs: $(length(pages)) pages, $(length(V)) violation(s) ($(round(time() - t0; digits=2))s)")
    exit(isempty(V) ? 0 : 1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end

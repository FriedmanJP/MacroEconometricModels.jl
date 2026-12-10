# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Custom American Economic Association (AEA) author-date citation and bibliography
# style (`Val{:aea}`) for DocumenterCitations.jl, plus non-canonical per-page
# bibliography hyperlink resolution to canonical `bibliography.md#<key>` anchors.

import Documenter
import DocumenterCitations
import Unicode

function _aea_tex(s::AbstractString)::String
    raw = strip(String(s))
    isempty(raw) && return ""
    escaped = replace(raw, r"(?<!\\)&" => "\\&", r"(?<!\\)%" => "\\%")
    md = try
        DocumenterCitations.tex_to_markdown(escaped)
    catch
        replace(raw, r"\{|\}" => "")
    end
    normed = Unicode.normalize(md, :NFC)
    return strip(replace(normed, "\u00a0" => " ", r"[\r\n\t ]+" => " "))
end

_aea_ensure_period(s::AbstractString)::String =
    isempty(s) ? "" : (endswith(s, '.') ? String(s) : string(s, "."))

function _aea_quoted_title(title_raw::AbstractString)::String
    t = _aea_tex(title_raw)
    isempty(t) && return ""
    inner = endswith(t, ('.', '?', '!')) ? t : string(t, ".")
    return string("\"", inner, "\"")
end

function _aea_pages(pages_raw::AbstractString)::String
    p = _aea_tex(pages_raw)
    isempty(p) && return ""
    p = replace(p, r"^(?:pp?\.\s*)"i => "")
    m = match(r"^(\d+)\s*[-–—]+\s*(\d+)$", p)
    return m === nothing ? p : "$(m.captures[1])–$(m.captures[2])"
end

# In-text author surnames (R11):
# - 1 author:  `Last`
# - 2 authors: `Last1 and Last2` (never `&`)
# - 3 authors: `Last1, Last2, and Last3` (Oxford comma, all 3 listed)
# - 4+ authors (unless `starred`): `Last1 et al.` (plain non-italicized `et al.`)
function _aea_intext_authors(entry; starred::Bool=false)::String
    names_list = !isempty(entry.authors) ? entry.authors : entry.editors
    surnames = String[]
    for nm in names_list
        if DocumenterCitations._is_others(nm)
            push!(surnames, "et al.")
            continue
        end
        last_str = join(filter(!isempty, [_aea_tex(nm.particle), _aea_tex(nm.last)]), " ")
        !isempty(last_str) && push!(surnames, last_str)
    end
    isempty(surnames) && return "Anonymous"
    if length(surnames) >= 2 && surnames[end] == "et al."
        return "$(surnames[1]) et al."
    end
    n = length(surnames)
    if n == 1
        return surnames[1]
    elseif n == 2
        return "$(surnames[1]) and $(surnames[2])"
    elseif n == 3
        return "$(surnames[1]), $(surnames[2]), and $(surnames[3])"
    elseif !starred
        return "$(surnames[1]) et al."
    else
        return string(join(surnames[1:(end - 1)], ", "), ", and ", surnames[end])
    end
end

# Bibliography author list (R11):
# - First author inverted: `Last, First M.` (or `Last, First M., Jr.`)
# - Coauthors normal order: `First M. Last` (or `First M. Last, Jr.`)
# - 2 authors joined by `" and "`
# - 3–10 authors joined with commas + Oxford comma `", and "`
# - 11+ authors: first 7 + `", et al."`
function _aea_bib_authors(entry)::String
    names_list = !isempty(entry.authors) ? entry.authors : entry.editors
    isempty(names_list) && return "—"
    formatted = String[]
    has_others = false
    for (idx, nm) in enumerate(names_list)
        if DocumenterCitations._is_others(nm)
            has_others = true
            continue
        end
        first_mid = join(filter(!isempty, [_aea_tex(nm.first), _aea_tex(nm.middle)]), " ")
        last_part = join(filter(!isempty, [_aea_tex(nm.particle), _aea_tex(nm.last)]), " ")
        jr = _aea_tex(nm.junior)
        if idx == 1
            base = isempty(first_mid) ? last_part :
                   (isempty(last_part) ? first_mid : "$last_part, $first_mid")
            full = isempty(jr) ? base : "$base, $jr"
        else
            base = isempty(first_mid) ? last_part :
                   (isempty(last_part) ? first_mid : "$first_mid $last_part")
            full = isempty(jr) ? base : "$base, $jr"
        end
        !isempty(full) && push!(formatted, full)
    end
    isempty(formatted) && return "—"
    if has_others
        return string(join(formatted, ", "), ", et al.")
    end
    n = length(formatted)
    if n == 1
        return formatted[1]
    elseif n == 2
        return "$(formatted[1]) and $(formatted[2])"
    elseif n <= 10
        return string(join(formatted[1:(end - 1)], ", "), ", and ", formatted[end])
    else
        return string(join(formatted[1:7], ", "), ", et al.")
    end
end

function DocumenterCitations.format_citation(
    ::Val{:aea},
    cit::DocumenterCitations.CitationLink,
    entries,
    citations,
)
    cite_cmd = cit.cmd
    cite_cmd == :citep && (cite_cmd = :cite)
    cite_cmd == :citealt && (cite_cmd = :citet)
    cite_cmd == :citealp && (cite_cmd = :cite)

    note_str = isnothing(cit.note) ? "" : strip(cit.note)
    parts = String[]

    for (i, key) in enumerate(cit.keys)
        entry = get(entries, key, nothing)
        if entry === nothing
            @warn "aea_citations: citation key $(repr(key)) not found in references.bib."
            push!(parts, "???")
            continue
        end
        names = _aea_intext_authors(entry; starred=cit.starred)
        if i == 1 && cit.capitalize
            names = uppercasefirst(names)
        end
        year = _aea_tex(entry.date.year)
        isempty(year) && (year = "undated")

        if cite_cmd == :citet
            if length(cit.keys) == 1 && !isempty(note_str)
                push!(parts, "[$names ($year, $note_str)](@cite $key)")
            else
                push!(parts, "[$names ($year)](@cite $key)")
            end
        else
            push!(parts, "[$names $year](@cite $key)")
        end
    end

    if cite_cmd == :citet
        res = length(parts) == 2 ? "$(parts[1]) and $(parts[2])" : join(parts, ", ")
        if length(cit.keys) > 1 && !isempty(note_str)
            res *= " ($note_str)"
        end
        return res
    else
        body = join(parts, "; ")
        if !isempty(note_str)
            sep = length(parts) == 1 ? ", " : "; "
            body = string(body, sep, note_str)
        end
        return string("(", body, ")")
    end
end

function DocumenterCitations.format_bibliography_reference(::Val{:aea}, entry)
    authors_dot = _aea_ensure_period(_aea_bib_authors(entry))
    year = _aea_tex(entry.date.year)
    lead_text = isempty(year) ? authors_dot : "$authors_dot $(year)."
    lead = "[$lead_text](@aea-bibref $(entry.id))"

    ext_url = !isempty(entry.access.doi) ? DocumenterCitations.doi_url(entry) : strip(entry.access.url)
    etype = lowercase(strip(entry.type))

    if etype in ("book", "proceedings")
        raw_t = rstrip(_aea_tex(entry.title), '.')
        t_ital = isempty(raw_t) ? "" : "*$(raw_t)*"
        !isempty(ext_url) && !isempty(t_ital) && (t_ital = "[$t_ital]($ext_url)")
        pub = _aea_tex(entry.in.publisher)
        isempty(pub) && (pub = _aea_tex(entry.in.organization))
        pub_str = isempty(pub) ? "" : " $(_aea_ensure_period(rstrip(pub, '.')))"
        return isempty(t_ital) ? "$(lead)$(pub_str)" : "$(lead) $(t_ital).$(pub_str)"

    elseif etype in ("incollection", "inbook", "inproceedings")
        tq = _aea_quoted_title(DocumenterCitations.get_title(entry))
        bk = _aea_tex(DocumenterCitations.get_booktitle(entry))
        pg = _aea_pages(entry.in.pages)
        pub = _aea_tex(entry.in.publisher)
        if !isempty(bk) && bk != pub
            bk_ital = "*$(rstrip(bk, '.'))*"
            in_chunk = !isempty(pg) ? "In $(bk_ital), $(pg)" : "In $(bk_ital)"
            !isempty(ext_url) && (in_chunk = "[$in_chunk]($ext_url)")
            pub_chunk = (!isempty(pub) && pub != bk) ? " $(_aea_ensure_period(rstrip(pub, '.')))" : ""
            return "$(lead) $(tq) $(in_chunk).$(pub_chunk)"
        else
            pg_chunk = !isempty(pg) ? "$(pg). " : ""
            pub_chunk = !isempty(pub) ? rstrip(pub, '.') : "In Collected Volume"
            !isempty(ext_url) && (pub_chunk = "[$pub_chunk]($ext_url)")
            return "$(lead) $(tq) $(pg_chunk)$(_aea_ensure_period(pub_chunk))"
        end

    elseif etype in ("techreport", "misc", "unpublished", "manual", "phdthesis", "mastersthesis")
        tq = _aea_quoted_title(entry.title)
        inst = _aea_tex(entry.in.institution)
        rtype = _aea_tex(get(entry.fields, "type", ""))
        num = _aea_tex(entry.in.number)
        isempty(num) && (num = _aea_tex(entry.in.volume))
        spec = if !isempty(rtype) && !isempty(inst) && occursin(lowercase(inst), lowercase(rtype))
            strip(join(filter(!isempty, [rtype, num]), " "))
        else
            strip(join(filter(!isempty, [inst, rtype, num]), " "))
        end
        isempty(spec) && (spec = _aea_tex(entry.access.howpublished))
        isempty(spec) && (spec = _aea_tex(entry.in.school))
        isempty(spec) && (spec = _aea_tex(entry.in.journal))
        isempty(spec) && (spec = "Working Paper")
        spec_clean = rstrip(spec, '.')
        !isempty(ext_url) && (spec_clean = "[$spec_clean]($ext_url)")
        return "$(lead) $(tq) $(spec_clean)."

    else
        # Default / @article: Authors. YYYY. "Title." *Journal* Volume (Issue): Pages.
        tq = _aea_quoted_title(entry.title)
        j = _aea_tex(entry.in.journal)
        vol = _aea_tex(entry.in.volume)
        num = _aea_tex(entry.in.number)
        pg = _aea_pages(entry.in.pages)
        vol_str = vol
        !isempty(num) && (vol_str = isempty(vol_str) ? "($num)" : "$vol_str ($num)")
        j_ital = isempty(j) ? "" : "*$(rstrip(j, '.'))*"
        tail = !isempty(vol_str) && !isempty(pg) ? " $(vol_str): $(pg)" :
               !isempty(vol_str) ? " $(vol_str)" :
               !isempty(pg) ? ": $(pg)" : ""
        container = strip(string(j_ital, tail))
        !isempty(ext_url) && !isempty(container) && (container = "[$container]($ext_url)")
        return isempty(container) ? "$(lead) $(tq)" : "$(lead) $(tq) $(container)."
    end
end

DocumenterCitations.bib_html_list_style(::Val{:aea}) = :ul
DocumenterCitations.bib_sorting(::Val{:aea}) = :nyt

# -----------------------------------------------------------------------------
# Pipeline pass: hyperlink non-canonical `## References` entries to canonical
# `bibliography.md#<key>` via native `Documenter.PageLink` (works identically
# under `prettyurls=true` and `prettyurls=false` and any subdirectory depth),
# while unwrapping `@aea-bibref` on canonical `bibliography.md` (zero self-link).
# -----------------------------------------------------------------------------

abstract type LinkNonCanonicalBibliography <: Documenter.Builder.DocumentPipeline end

Documenter.Selectors.order(::Type{LinkNonCanonicalBibliography}) = 2.135

function _unwrap_ast_node!(node::Documenter.MarkdownAST.Node)
    parent = node.parent
    parent === nothing && return nothing
    old_children = collect(parent.children)
    grandchildren = collect(node.children)
    for c in old_children
        Documenter.MarkdownAST.unlink!(c)
    end
    for gc in grandchildren
        Documenter.MarkdownAST.unlink!(gc)
    end
    for c in old_children
        if c === node
            for gc in grandchildren
                push!(parent.children, gc)
            end
        else
            push!(parent.children, c)
        end
    end
    return nothing
end

function _resolve_aea_bibref_tree!(
    root::Documenter.MarkdownAST.Node,
    page::Documenter.Page,
    canonical_block::Bool,
    bib::DocumenterCitations.CitationBibliography,
    build_to_page::Dict{String,Documenter.Page},
)
    for child in collect(root.children)
        if child.element isa Documenter.MarkdownAST.Link &&
           startswith(child.element.destination, "@aea-bibref ")
            key = strip(child.element.destination[(length("@aea-bibref ") + 1):end])
            resolved = false
            if !canonical_block && haskey(bib.anchor_keys, key)
                anchor_key = bib.anchor_keys[key]
                if Documenter.anchor_exists(bib.anchor_map, anchor_key)
                    anchor = Documenter.anchor(bib.anchor_map, anchor_key)
                    target_page = get(build_to_page, anchor.file, nothing)
                    if target_page !== nothing && target_page !== page
                        child.element = Documenter.PageLink(target_page, anchor.id)
                        resolved = true
                    end
                end
            end
            resolved || _unwrap_ast_node!(child)
        else
            _resolve_aea_bibref_tree!(child, page, canonical_block, bib, build_to_page)
        end
    end
    return nothing
end

function Documenter.Selectors.runner(::Type{LinkNonCanonicalBibliography}, doc::Documenter.Document)
    Documenter.is_doctest_only(doc, "LinkNonCanonicalBibliography") && return
    bib = try
        Documenter.getplugin(doc, DocumenterCitations.CitationBibliography)
    catch
        return
    end
    build_to_page = Dict{String,Documenter.Page}(
        p.build => p for (_, p) in doc.blueprint.pages
    )
    for (_, page) in doc.blueprint.pages
        for node in DocumenterCitations.AbstractTrees.PreOrderDFS(page.mdast)
            node.element isa DocumenterCitations.BibliographyNode || continue
            bnode = node.element
            for item in bnode.items
                _resolve_aea_bibref_tree!(item.reference, page, bnode.canonical, bib, build_to_page)
            end
        end
    end
    return nothing
end

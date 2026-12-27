# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# refs() — Multi-Format Bibliographic References
# =============================================================================

const _RefEntry = @NamedTuple{
    key::Symbol, authors::String, year::Int, title::String,
    journal::String, volume::String, issue::String, pages::String,
    doi::String, isbn::String, publisher::String, entry_type::Symbol
}

const _REFS_TOML_CACHE = Base.OncePerProcess{Dict{String,Any}}() do
    TOML.parsefile(joinpath(_data_dir(), "references.toml"))
end

const _REFERENCES = _LazyDict{Symbol, _RefEntry}() do
    raw = _REFS_TOML_CACHE()["references"]
    out = Dict{Symbol, _RefEntry}()
    sizehint!(out, length(raw))
    for (k, d) in raw
        ks = Symbol(k)
        out[ks] = (
            key = ks,
            authors = String(d["authors"]),
            year = Int(d["year"]),
            title = String(d["title"]),
            journal = String(d["journal"]),
            volume = String(d["volume"]),
            issue = String(d["issue"]),
            pages = String(d["pages"]),
            doi = String(d["doi"]),
            isbn = String(d["isbn"]),
            publisher = String(d["publisher"]),
            entry_type = Symbol(d["entry_type"]),
        )
    end
    return out
end

const _TYPE_REFS = _LazyDict{Symbol, Vector{Symbol}}() do
    raw = _REFS_TOML_CACHE()["type_refs"]
    out = Dict{Symbol, Vector{Symbol}}()
    sizehint!(out, length(raw))
    for (k, v) in raw
        out[Symbol(k)] = Symbol.(v)
    end
    return out
end

# ICA method → additional ref keys (appended to ICASVARResult base refs)
const _ICA_METHOD_REFS = Dict{Symbol, Vector{Symbol}}(
    :fastica => [:hyvarinen1999],
    :jade => [:cardoso_souloumiac1993],
    :sobi => [:belouchrani1997],
    :dcov => [:szekely_rizzo_bakirov2007, :matteson_tsay2017],
    :hsic => [:gretton2005],
    :cvm => [:herwartz_plodt2016],
)

# ML distribution → additional ref keys
const _ML_DIST_REFS = Dict{Symbol, Vector{Symbol}}(
    :student_t => Symbol[],
    :mixture_normal => [:lanne_lutkepohl2010],
    :mixture_normal_asym => [:gourieroux_monfort_renne2020],
    :pml => [:gourieroux_monfort_renne2017],
    :skew_normal => [:azzalini1985],
)

# =============================================================================
# Format Functions
# =============================================================================

function _delatex(s::String)
    out = s
    out = replace(out, "\\\"u" => "\u00fc")      # ü
    out = replace(out, "\\\"a" => "\u00e4")      # ä
    out = replace(out, "\\\"o" => "\u00f6")      # ö
    out = replace(out, "\\\"A" => "\u00c4")      # Ä
    out = replace(out, "{\\'a}" => "\u00e1")     # á
    out = replace(out, "\\'a" => "\u00e1")       # á
    out = replace(out, "{\\'c}" => "\u0107")     # ć
    out = replace(out, "\\'c" => "\u0107")       # ć
    out = replace(out, "{\\'e}" => "\u00e9")     # é
    out = replace(out, "\\'e" => "\u00e9")       # é
    out = replace(out, "{\\'\\i}" => "\u00ed")   # í
    out = replace(out, "\\\\'\\i" => "\u00ed")   # í  (for Antolín-Díaz)
    out = replace(out, "\\'\\i" => "\u00ed")     # í
    out = replace(out, "{\\'i}" => "\u00ed")     # í
    out = replace(out, "\\\\'i" => "\u00ed")     # í
    out = replace(out, "\\'i" => "\u00ed")       # í
    out = replace(out, "{\\'n}" => "\u0144")     # ń
    out = replace(out, "\\'n" => "\u0144")       # ń
    out = replace(out, "{\\'o}" => "\u00f3")     # ó
    out = replace(out, "\\'o" => "\u00f3")       # ó
    out = replace(out, "{\\'u}" => "\u00fa")     # ú
    out = replace(out, "\\'u" => "\u00fa")       # ú
    out = replace(out, "{\\`a}" => "\u00e0")     # à
    out = replace(out, "\\`a" => "\u00e0")       # à
    out = replace(out, "{\\`O}" => "\u00d2")     # Ò
    out = replace(out, "\\`O" => "\u00d2")       # Ò
    out = replace(out, "\\v{e}" => "\u011b")     # ě
    out = replace(out, "{\\o}" => "\u00f8")      # ø
    out = replace(out, r"\\o(?:\{\}|(?![A-Za-z]))" => "\u00f8")  # ø
    out = replace(out, "{\\O}" => "\u00d8")      # Ø
    out = replace(out, r"\\O(?:\{\}|(?![A-Za-z]))" => "\u00d8")  # Ø
    out = replace(out, "{\\c{c}}" => "\u00e7")   # ç
    out = replace(out, "\\c{c}" => "\u00e7")     # ç
    out = replace(out, "\\&" => "&")
    out = replace(out, "---" => "\u2014")        # em-dash
    out = replace(out, "--" => "\u2013")         # en-dash
    out = replace(out, r"\{|\}" => "")           # strip remaining braces
    out
end

# Format BibTeX-style `"Last1, First1 and Last2, First2 and ..."` in AEA bibliography
# style (R11): invert ONLY the first author (`Last1, First1`), format coauthors in normal
# order (`First2 Last2`), join 2 authors with `" and "` and 3–10 authors with commas +
# Oxford comma `", and "` (11+ authors: first 7 + `", et al."`).
function _format_aea_authors(authors_raw::AbstractString; delatex::Bool=true)::String
    raw_parts = strip.(split(String(authors_raw), " and "))
    isempty(raw_parts) && return ""
    formatted = Vector{String}(undef, length(raw_parts))
    for (idx, part) in enumerate(raw_parts)
        p = delatex ? _delatex(String(part)) : String(part)
        if idx == 1
            formatted[idx] = p
        else
            pieces = strip.(split(p, ","))
            if length(pieces) == 1
                formatted[idx] = String(pieces[1])
            elseif length(pieces) == 2
                formatted[idx] = "$(pieces[2]) $(pieces[1])"
            else
                formatted[idx] = "$(pieces[2]) $(pieces[1]), $(join(pieces[3:end], ", "))"
            end
        end
    end
    n = length(formatted)
    if n == 1
        return formatted[1]
    elseif n == 2
        return "$(formatted[1]) and $(formatted[2])"
    elseif n <= 10
        return string(join(formatted[1:end-1], ", "), ", and ", formatted[end])
    else
        return string(join(formatted[1:7], ", "), ", et al.")
    end
end

_ensure_period(s::AbstractString) = endswith(s, '.') ? String(s) : string(s, ".")
_quote_punct(s::AbstractString) = endswith(s, ('.', '?', '!')) ? String(s) : string(s, ".")

function _format_ref_text(io::IO, r::_RefEntry)
    a = _ensure_period(_format_aea_authors(r.authors; delatex=true))
    t = _delatex(r.title)
    tq = _quote_punct(t)
    if r.entry_type == :book
        pub = _ensure_period(rstrip(_delatex(r.publisher), '.'))
        println(io, "$a $(r.year). *$(rstrip(t, '.'))*. $pub")
        !isempty(r.isbn) && println(io, "  ISBN: $(r.isbn)")
    elseif r.entry_type == :incollection
        j = _delatex(r.journal)
        pages = _delatex(r.pages)
        pub = _delatex(r.publisher)
        if !isempty(j)
            in_str = !isempty(pages) ? "In *$(rstrip(j, '.'))*, $pages." : "In *$(rstrip(j, '.'))*."
            pub_str = !isempty(pub) ? " $(_ensure_period(rstrip(pub, '.')))" : ""
            println(io, "$a $(r.year). \"$tq\" $in_str$pub_str")
        else
            pg_str = !isempty(pages) ? "$pages. " : ""
            pub_str = !isempty(pub) ? _ensure_period(rstrip(pub, '.')) : ""
            println(io, "$a $(r.year). \"$tq\" $pg_str$pub_str")
        end
        !isempty(r.doi) && println(io, "  DOI: https://doi.org/$(r.doi)")
    elseif r.entry_type == :techreport
        j = _delatex(r.journal)
        vol = _delatex(r.volume)
        inst = strip(join(filter(!isempty, [j, vol]), " "))
        isempty(inst) && (inst = _delatex(r.publisher))
        println(io, "$a $(r.year). \"$tq\" $(_ensure_period(rstrip(inst, '.')))")
        !isempty(r.doi) && println(io, "  DOI: https://doi.org/$(r.doi)")
    else
        j = _delatex(r.journal)
        vol_str = r.volume
        !isempty(r.issue) && (vol_str *= " ($(r.issue))")
        pages = _delatex(r.pages)
        tail = !isempty(vol_str) && !isempty(pages) ? " $vol_str: $pages." :
               !isempty(vol_str) ? " $vol_str." :
               !isempty(pages) ? ": $pages." : "."
        println(io, "$a $(r.year). \"$tq\" *$j*$tail")
        !isempty(r.doi) && println(io, "  DOI: https://doi.org/$(r.doi)")
    end
end

function _format_ref_latex(io::IO, r::_RefEntry)
    key = r.key
    a = _ensure_period(_format_aea_authors(r.authors; delatex=false))
    tq = _quote_punct(r.title)
    doi_str = !isempty(r.doi) ? " \\url{https://doi.org/$(r.doi)}" : ""
    if r.entry_type == :book
        pub = _ensure_period(rstrip(r.publisher, '.'))
        println(io, "\\bibitem{$key} $a $(r.year). \\textit{$(rstrip(r.title, '.'))}. $pub",
            !isempty(r.isbn) ? " ISBN: $(r.isbn)." : "")
    elseif r.entry_type == :incollection
        if !isempty(r.journal)
            in_str = !isempty(r.pages) ? "In \\textit{$(rstrip(r.journal, '.'))}, $(r.pages)." : "In \\textit{$(rstrip(r.journal, '.'))}."
            pub_str = !isempty(r.publisher) ? " $(_ensure_period(rstrip(r.publisher, '.')))" : ""
            println(io, "\\bibitem{$key} $a $(r.year). ``$tq'' $in_str$pub_str$doi_str")
        else
            pg_str = !isempty(r.pages) ? "$(r.pages). " : ""
            pub_str = !isempty(r.publisher) ? _ensure_period(rstrip(r.publisher, '.')) : ""
            println(io, "\\bibitem{$key} $a $(r.year). ``$tq'' $pg_str$pub_str$doi_str")
        end
    elseif r.entry_type == :techreport
        inst = strip(join(filter(!isempty, [r.journal, r.volume]), " "))
        isempty(inst) && (inst = r.publisher)
        println(io, "\\bibitem{$key} $a $(r.year). ``$tq'' $(_ensure_period(rstrip(inst, '.')))$doi_str")
    else
        vol_str = r.volume
        !isempty(r.issue) && (vol_str *= " ($(r.issue))")
        tail = !isempty(vol_str) && !isempty(r.pages) ? " $vol_str: $(r.pages)." :
               !isempty(vol_str) ? " $vol_str." :
               !isempty(r.pages) ? ": $(r.pages)." : "."
        println(io, "\\bibitem{$key} $a $(r.year). ``$tq'' \\textit{$(r.journal)}$tail$doi_str")
    end
end

function _format_ref_bibtex(io::IO, r::_RefEntry)
    key = r.key
    if r.entry_type == :book
        println(io, "@book{$key,")
        println(io, "  author    = {$(r.authors)},")
        println(io, "  title     = {$(r.title)},")
        println(io, "  year      = {$(r.year)},")
        println(io, "  publisher = {$(r.publisher)},")
        !isempty(r.isbn) && println(io, "  isbn      = {$(r.isbn)},")
        !isempty(r.doi) && println(io, "  doi       = {$(r.doi)},")
        println(io, "}")
    else
        etype = r.entry_type == :incollection ? "incollection" : "article"
        println(io, "@$etype{$key,")
        println(io, "  author  = {$(r.authors)},")
        println(io, "  title   = {$(r.title)},")
        btype = r.entry_type == :incollection ? "booktitle" : "journal"
        println(io, "  $btype = {$(r.journal)},")
        println(io, "  year    = {$(r.year)},")
        !isempty(r.volume) && println(io, "  volume  = {$(r.volume)},")
        !isempty(r.issue) && println(io, "  number  = {$(r.issue)},")
        !isempty(r.pages) && println(io, "  pages   = {$(r.pages)},")
        !isempty(r.doi) && println(io, "  doi     = {$(r.doi)},")
        println(io, "}")
    end
end

function _format_ref_html(io::IO, r::_RefEntry)
    a = _ensure_period(_format_aea_authors(r.authors; delatex=true))
    t = _delatex(r.title)
    tq = _quote_punct(t)
    doi_link = !isempty(r.doi) ? " <a href=\"https://doi.org/$(r.doi)\">DOI</a>" : ""
    if r.entry_type == :book
        isbn_str = !isempty(r.isbn) ? " ISBN: $(r.isbn)." : ""
        pub = _ensure_period(rstrip(_delatex(r.publisher), '.'))
        println(io, "<p>$a $(r.year). <em>$(rstrip(t, '.'))</em>. $pub$isbn_str$doi_link</p>")
    elseif r.entry_type == :incollection
        j = _delatex(r.journal)
        pages = _delatex(r.pages)
        pub = _delatex(r.publisher)
        if !isempty(j)
            in_str = !isempty(pages) ? "In <em>$(rstrip(j, '.'))</em>, $pages." : "In <em>$(rstrip(j, '.'))</em>."
            pub_str = !isempty(pub) ? " $(_ensure_period(rstrip(pub, '.')))" : ""
            println(io, "<p>$a $(r.year). &ldquo;$tq&rdquo; $in_str$pub_str$doi_link</p>")
        else
            pg_str = !isempty(pages) ? "$pages. " : ""
            pub_str = !isempty(pub) ? _ensure_period(rstrip(pub, '.')) : ""
            println(io, "<p>$a $(r.year). &ldquo;$tq&rdquo; $pg_str$pub_str$doi_link</p>")
        end
    elseif r.entry_type == :techreport
        j = _delatex(r.journal)
        vol = _delatex(r.volume)
        inst = strip(join(filter(!isempty, [j, vol]), " "))
        isempty(inst) && (inst = _delatex(r.publisher))
        println(io, "<p>$a $(r.year). &ldquo;$tq&rdquo; $(_ensure_period(rstrip(inst, '.')))$doi_link</p>")
    else
        j = _delatex(r.journal)
        vol_str = r.volume
        !isempty(r.issue) && (vol_str *= " ($(r.issue))")
        pages = _delatex(r.pages)
        tail = !isempty(vol_str) && !isempty(pages) ? " $vol_str: $pages." :
               !isempty(vol_str) ? " $vol_str." :
               !isempty(pages) ? ": $pages." : "."
        println(io, "<p>$a $(r.year). &ldquo;$tq&rdquo; <em>$j</em>$tail$doi_link</p>")
    end
end

function _format_ref(io::IO, r::_RefEntry, format::Symbol)
    if format === :text
        _format_ref_text(io, r)
    elseif format === :latex
        _format_ref_latex(io, r)
    elseif format === :bibtex
        _format_ref_bibtex(io, r)
    elseif format === :html
        _format_ref_html(io, r)
    else
        throw(ArgumentError("Unknown format: :$format. Use :text, :latex, :html, or :bibtex."))
    end
end

# =============================================================================
# Public refs() Methods
# =============================================================================

"""
    refs([io::IO], x; format=get_display_backend())

Print bibliographic references for a model, result, or method.

Supports four output formats via the `format` keyword:
- `:text` — AEA plain text (default, follows `get_display_backend()`)
- `:latex` — `\\bibitem{}` entries
- `:bibtex` — BibTeX `@article{}`/`@book{}` entries
- `:html` — HTML with clickable DOI links

# Dispatch
- **Instance dispatch**: `refs(model)` prints references for the model type
- **Symbol dispatch**: `refs(:fastica)` prints references for a method name

# Examples
```julia
model = estimate_var(Y, 2)
refs(model)                        # AEA text to stdout
refs(model; format=:bibtex)        # BibTeX entries

refs(:johansen)                    # Johansen (1991)
refs(:fastica; format=:latex)      # Hyvärinen (1999) as \\bibitem
```
"""
function refs(io::IO, keys::Vector{Symbol}; format::Symbol=get_display_backend())
    format in (:text, :latex, :html, :bibtex) ||
        throw(ArgumentError("Unknown format: :$format. Use :text, :latex, :html, or :bibtex."))
    for k in keys
        haskey(_REFERENCES, k) || throw(ArgumentError("Unknown reference key: $k"))
        _format_ref(io, _REFERENCES[k], format)
    end
end

# --- Symbol dispatch ---
function refs(io::IO, method::Symbol; format::Symbol=get_display_backend())
    haskey(_TYPE_REFS, method) || throw(ArgumentError("Unknown method/type: $method"))
    refs(io, _TYPE_REFS[method]; format=format)
end

# --- Instance dispatch: use type name to look up refs ---
function _refs_for_type(io::IO, x; format::Symbol=get_display_backend())
    tname = Symbol(nameof(typeof(x)))
    haskey(_TYPE_REFS, tname) || throw(ArgumentError("No references available for type: $tname"))
    refs(io, _TYPE_REFS[tname]; format=format)
end

# VAR types
refs(io::IO, ::VARModel; kw...) = refs(io, _TYPE_REFS[:VARModel]; kw...)
refs(io::IO, ::ImpulseResponse; kw...) = refs(io, _TYPE_REFS[:ImpulseResponse]; kw...)
refs(io::IO, ::BayesianImpulseResponse; kw...) = refs(io, _TYPE_REFS[:BayesianImpulseResponse]; kw...)
refs(io::IO, ::FEVD; kw...) = refs(io, _TYPE_REFS[:FEVD]; kw...)
refs(io::IO, ::BayesianFEVD; kw...) = refs(io, _TYPE_REFS[:BayesianFEVD]; kw...)
refs(io::IO, ::HistoricalDecomposition; kw...) = refs(io, _TYPE_REFS[:HistoricalDecomposition]; kw...)
refs(io::IO, ::BayesianHistoricalDecomposition; kw...) = refs(io, _TYPE_REFS[:BayesianHistoricalDecomposition]; kw...)
refs(io::IO, ::AriasSVARResult; kw...) = refs(io, _TYPE_REFS[:AriasSVARResult]; kw...)
refs(io::IO, ::BayesianSetIdentifiedSVAR; kw...) = refs(io, _TYPE_REFS[:BayesianSetIdentifiedSVAR]; kw...)
refs(io::IO, ::RobustBayesResult; kw...) = refs(io, _TYPE_REFS[:RobustBayesResult]; kw...)
refs(io::IO, ::UhligSVARResult; kw...) = refs(io, _TYPE_REFS[:UhligSVARResult]; kw...)
refs(io::IO, ::ProxySVARResult; kw...) = refs(io, _TYPE_REFS[:ProxySVARResult]; kw...)
refs(io::IO, ::SVARModel; kw...) = refs(io, _TYPE_REFS[:SVARModel]; kw...)
refs(io::IO, ::MaxShareResult; kw...) = refs(io, _TYPE_REFS[:MaxShareResult]; kw...)
refs(io::IO, ::SVECResult; kw...) = refs(io, _TYPE_REFS[:SVECResult]; kw...)
refs(io::IO, ::SVARPattern; kw...) = refs(io, _TYPE_REFS[:SVARPattern]; kw...)
refs(io::IO, ::SVARRestrictions; kw...) = refs(io, _TYPE_REFS[:SVARRestrictions]; kw...)
refs(io::IO, ::IdentificationStatus; kw...) = refs(io, _TYPE_REFS[:IdentificationStatus]; kw...)
refs(io::IO, ::SignIdentifiedSet; kw...) = refs(io, _TYPE_REFS[:SignIdentifiedSet]; kw...)
refs(io::IO, ::ConditionalForecast; kw...) = refs(io, _TYPE_REFS[:ConditionalForecast]; kw...)
refs(io::IO, ::MinnesotaHyperparameters; kw...) = refs(io, _TYPE_REFS[:MinnesotaHyperparameters]; kw...)
refs(io::IO, ::BVARPosterior; kw...) = refs(io, _TYPE_REFS[:BVARPosterior]; kw...)

# State-space module (EV-37, #445)
refs(io::IO, ::StateSpaceModel; kw...) = refs(io, _TYPE_REFS[:StateSpaceModel]; kw...)

# Input-Output analysis
refs(io::IO, ::IOData; kw...) = refs(io, _TYPE_REFS[:IOData]; kw...)
refs(io::IO, ::LeontiefModel; kw...) = refs(io, _TYPE_REFS[:LeontiefModel]; kw...)
refs(io::IO, ::GhoshModel; kw...) = refs(io, _TYPE_REFS[:GhoshModel]; kw...)
refs(io::IO, ::IOMultipliers; kw...) = refs(io, _TYPE_REFS[:IOMultipliers]; kw...)
refs(io::IO, ::LinkageResult; kw...) = refs(io, _TYPE_REFS[:LinkageResult]; kw...)
refs(io::IO, ::SDAResult; kw...) = refs(io, _TYPE_REFS[:SDAResult]; kw...)
refs(io::IO, ::RASResult; kw...) = refs(io, _TYPE_REFS[:RASResult]; kw...)
refs(io::IO, ::ExtractionResult; kw...) = refs(io, _TYPE_REFS[:ExtractionResult]; kw...)

refs(io::IO, ::PriceModelResult; kw...) = refs(io, _TYPE_REFS[:PriceModelResult]; kw...)
refs(io::IO, ::ImpactResult; kw...) = refs(io, _TYPE_REFS[:ImpactResult]; kw...)
refs(io::IO, ::NetworkStatsResult; kw...) = refs(io, _TYPE_REFS[:NetworkStatsResult]; kw...)
refs(io::IO, ::FootprintResult; kw...) = refs(io, _TYPE_REFS[:FootprintResult]; kw...)
refs(io::IO, ::RegionalFootprintResult; kw...) = refs(io, _TYPE_REFS[:RegionalFootprintResult]; kw...)
refs(io::IO, ::VerticalSpecialization; kw...) = refs(io, _TYPE_REFS[:VerticalSpecialization]; kw...)
refs(io::IO, ::ExportDecomposition; kw...) = refs(io, _TYPE_REFS[:ExportDecomposition]; kw...)
refs(io::IO, ::ProductionNetwork; kw...) = refs(io, _TYPE_REFS[:ProductionNetwork]; kw...)
refs(io::IO, ::BFEquilibrium; kw...) = refs(io, _TYPE_REFS[:BFEquilibrium]; kw...)
refs(io::IO, ::BFLocal; kw...) = refs(io, _TYPE_REFS[:BFLocal]; kw...)
refs(io::IO, ::BFElasticities; kw...) = refs(io, _TYPE_REFS[:BFElasticities]; kw...)
refs(io::IO, ::BFShockCurve; kw...) = refs(io, _TYPE_REFS[:BFShockCurve]; kw...)
refs(io::IO, ::BFWedgeDecomp; kw...) = refs(io, _TYPE_REFS[:BFWedgeDecomp]; kw...)
refs(io::IO, ::BFMisallocation; kw...) = refs(io, _TYPE_REFS[:BFMisallocation]; kw...)

# LP types
refs(io::IO, ::LPModel; kw...) = refs(io, _TYPE_REFS[:LPModel]; kw...)
refs(io::IO, ::LPImpulseResponse; kw...) = refs(io, _TYPE_REFS[:LPImpulseResponse]; kw...)
refs(io::IO, ::LPIVModel; kw...) = refs(io, _TYPE_REFS[:LPIVModel]; kw...)
refs(io::IO, ::SmoothLPModel; kw...) = refs(io, _TYPE_REFS[:SmoothLPModel]; kw...)
refs(io::IO, ::StateLPModel; kw...) = refs(io, _TYPE_REFS[:StateLPModel]; kw...)
refs(io::IO, ::PropensityLPModel; kw...) = refs(io, _TYPE_REFS[:PropensityLPModel]; kw...)
refs(io::IO, ::StructuralLP; kw...) = refs(io, _TYPE_REFS[:StructuralLP]; kw...)
refs(io::IO, ::LPForecast; kw...) = refs(io, _TYPE_REFS[:LPForecast]; kw...)
refs(io::IO, ::LPFEVD; kw...) = refs(io, _TYPE_REFS[:LPFEVD]; kw...)

# Factor models
refs(io::IO, ::FactorModel; kw...) = refs(io, _TYPE_REFS[:FactorModel]; kw...)
refs(io::IO, ::DynamicFactorModel; kw...) = refs(io, _TYPE_REFS[:DynamicFactorModel]; kw...)
refs(io::IO, ::GeneralizedDynamicFactorModel; kw...) = refs(io, _TYPE_REFS[:GeneralizedDynamicFactorModel]; kw...)
refs(io::IO, ::FactorForecast; kw...) = refs(io, _TYPE_REFS[:FactorForecast]; kw...)
refs(io::IO, ::HallinLiskaResult; kw...) = refs(io, _TYPE_REFS[:HallinLiskaResult]; kw...)
refs(io::IO, ::BaiNgQResult; kw...) = refs(io, _TYPE_REFS[:BaiNgQResult]; kw...)
refs(io::IO, ::AmengualWatsonResult; kw...) = refs(io, _TYPE_REFS[:AmengualWatsonResult]; kw...)

# FAVAR & Structural DFM
refs(io::IO, ::FAVARModel; kw...) = refs(io, _TYPE_REFS[:FAVARModel]; kw...)
refs(io::IO, ::BayesianFAVARPosterior; kw...) = refs(io, _TYPE_REFS[:BayesianFAVARPosterior]; kw...)
refs(io::IO, m::StructuralDFM; kw...) =
    refs(io, m.method === :fhlz ? [:forni_hallin_lippi_zaffaroni2015, :forni_hallin_lippi_zaffaroni2017] :
             _TYPE_REFS[:StructuralDFM]; kw...)
refs(io::IO, ::QuantileFactorModel; kw...) = refs(io, _TYPE_REFS[:QuantileFactorModel]; kw...)
refs(io::IO, ::FHLZModel; kw...) = refs(io, _TYPE_REFS[:FHLZModel]; kw...)

# Unit root tests
refs(io::IO, ::ADFResult; kw...) = refs(io, _TYPE_REFS[:ADFResult]; kw...)
refs(io::IO, ::KPSSResult; kw...) = refs(io, _TYPE_REFS[:KPSSResult]; kw...)
refs(io::IO, ::PPResult; kw...) = refs(io, _TYPE_REFS[:PPResult]; kw...)
refs(io::IO, ::ZAResult; kw...) = refs(io, _TYPE_REFS[:ZAResult]; kw...)
refs(io::IO, ::NgPerronResult; kw...) = refs(io, _TYPE_REFS[:NgPerronResult]; kw...)
refs(io::IO, ::JohansenResult; kw...) = refs(io, _TYPE_REFS[:JohansenResult]; kw...)

# VECM
refs(io::IO, ::VECMModel; kw...) = refs(io, _TYPE_REFS[:VECMModel]; kw...)
refs(io::IO, ::VECMForecast; kw...) = refs(io, _TYPE_REFS[:VECMForecast]; kw...)
refs(io::IO, ::VECMGrangerResult; kw...) = refs(io, _TYPE_REFS[:VECMGrangerResult]; kw...)
refs(io::IO, ::VECMRestrictionTest; kw...) = refs(io, _TYPE_REFS[:VECMRestrictionTest]; kw...)  # EV-38 (#446)

# ARIMA
refs(io::IO, ::ARModel; kw...) = refs(io, _TYPE_REFS[:ARModel]; kw...)
refs(io::IO, ::MAModel; kw...) = refs(io, _TYPE_REFS[:MAModel]; kw...)
refs(io::IO, ::ARMAModel; kw...) = refs(io, _TYPE_REFS[:ARMAModel]; kw...)
refs(io::IO, ::ARIMAModel; kw...) = refs(io, _TYPE_REFS[:ARIMAModel]; kw...)
refs(io::IO, ::SARIMAModel; kw...) = refs(io, _TYPE_REFS[:SARIMAModel]; kw...)
refs(io::IO, ::ARIMAForecast; kw...) = refs(io, _TYPE_REFS[:ARIMAForecast]; kw...)
refs(io::IO, ::ARIMAOrderSelection; kw...) = refs(io, _TYPE_REFS[:ARIMAOrderSelection]; kw...)

# ARFIMA / long memory (EV-13)
refs(io::IO, ::ARFIMAModel; kw...) = refs(io, _TYPE_REFS[:ARFIMAModel]; kw...)
refs(io::IO, ::GPHResult; kw...) = refs(io, _TYPE_REFS[:GPHResult]; kw...)
refs(io::IO, ::LocalWhittleResult; kw...) = refs(io, _TYPE_REFS[:LocalWhittleResult]; kw...)

# MIDAS (EV-01)
refs(io::IO, ::MIDASModel; kw...) = refs(io, _TYPE_REFS[:MIDASModel]; kw...)
refs(io::IO, ::MIDASForecast; kw...) = refs(io, _TYPE_REFS[:MIDASForecast]; kw...)

# ARDL & bounds test (EV-08, #416)
refs(io::IO, ::ARDLModel; kw...) = refs(io, _TYPE_REFS[:ARDLModel]; kw...)
refs(io::IO, ::ARDLBoundsTest; kw...) = refs(io, _TYPE_REFS[:ARDLBoundsTest]; kw...)
# NARDL — nonlinear ARDL (EV-09, #417)
refs(io::IO, ::NARDLModel; kw...) = refs(io, _TYPE_REFS[:NARDLModel]; kw...)
refs(io::IO, ::NARDLSymmetryTest; kw...) = refs(io, _TYPE_REFS[:NARDLSymmetryTest]; kw...)
refs(io::IO, ::NARDLMultipliers; kw...) = refs(io, _TYPE_REFS[:NARDLMultipliers]; kw...)

# Panel ARDL: PMG / MG / DFE (EV-23, #431)
refs(io::IO, ::PMGModel; kw...) = refs(io, _TYPE_REFS[:PMGModel]; kw...)

# GMM
refs(io::IO, ::GMMModel; kw...) = refs(io, _TYPE_REFS[:GMMModel]; kw...)

# SMM
refs(io::IO, ::SMMModel; kw...) = refs(io, _TYPE_REFS[:SMMModel]; kw...)

# Volatility models
refs(io::IO, ::ARCHModel; kw...) = refs(io, _TYPE_REFS[:ARCHModel]; kw...)
refs(io::IO, ::GARCHModel; kw...) = refs(io, _TYPE_REFS[:GARCHModel]; kw...)
refs(io::IO, ::EGARCHModel; kw...) = refs(io, _TYPE_REFS[:EGARCHModel]; kw...)
refs(io::IO, ::GJRGARCHModel; kw...) = refs(io, _TYPE_REFS[:GJRGARCHModel]; kw...)
refs(io::IO, ::GARCHMIDASModel; kw...) = refs(io, _TYPE_REFS[:GARCHMIDASModel]; kw...)
refs(io::IO, ::FIGARCHModel; kw...) = refs(io, _TYPE_REFS[:FIGARCHModel]; kw...)
refs(io::IO, ::FIEGARCHModel; kw...) = refs(io, _TYPE_REFS[:FIEGARCHModel]; kw...)
refs(io::IO, ::IGARCHModel; kw...) = refs(io, _TYPE_REFS[:IGARCHModel]; kw...)
refs(io::IO, ::CGARCHModel; kw...) = refs(io, _TYPE_REFS[:CGARCHModel]; kw...)
refs(io::IO, ::APARCHModel; kw...) = refs(io, _TYPE_REFS[:APARCHModel]; kw...)
refs(io::IO, ::MGARCHModel; kw...) = refs(io, _TYPE_REFS[:MGARCHModel]; kw...)   # EV-16 (#424)
refs(io::IO, ::SVModel; kw...) = refs(io, _TYPE_REFS[:SVModel]; kw...)
refs(io::IO, ::VolatilityForecast; kw...) = refs(io, _TYPE_REFS[:VolatilityForecast]; kw...)

# Nonlinear time series (threshold/SETAR)
refs(io::IO, ::ThresholdModel; kw...) = refs(io, _TYPE_REFS[:ThresholdModel]; kw...)
refs(io::IO, ::HansenLinearityTest; kw...) = refs(io, _TYPE_REFS[:HansenLinearityTest]; kw...)
refs(io::IO, ::STARModel; kw...) = refs(io, _TYPE_REFS[:STARModel]; kw...)
refs(io::IO, ::MSModel; kw...) = refs(io, _TYPE_REFS[:MSModel]; kw...)

# Nonparametric regression & density (EV-33, #441)
refs(io::IO, ::KernelDensity; kw...) = refs(io, _TYPE_REFS[:KernelDensity]; kw...)
refs(io::IO, ::KernelRegression; kw...) = refs(io, _TYPE_REFS[:KernelRegression]; kw...)
refs(io::IO, ::LowessFit; kw...) = refs(io, _TYPE_REFS[:LowessFit]; kw...)

# Covariance estimators
refs(io::IO, ::NeweyWestEstimator; kw...) = refs(io, _TYPE_REFS[:NeweyWestEstimator]; kw...)
refs(io::IO, ::WhiteEstimator; kw...) = refs(io, _TYPE_REFS[:WhiteEstimator]; kw...)

# Normality tests
refs(io::IO, ::NormalityTestResult; kw...) = refs(io, _TYPE_REFS[:NormalityTestResult]; kw...)
refs(io::IO, ::NormalityTestSuite; kw...) = refs(io, _TYPE_REFS[:NormalityTestSuite]; kw...)

# Non-Gaussian types with variant-dependent refs
function refs(io::IO, r::ICASVARResult; format::Symbol=get_display_backend())
    base = _TYPE_REFS[:ICASVARResult]
    extra = get(_ICA_METHOD_REFS, r.method, Symbol[])
    refs(io, unique(vcat(base, extra)); format=format)
end

function refs(io::IO, r::NonGaussianMLResult; format::Symbol=get_display_backend())
    base = _TYPE_REFS[:NonGaussianMLResult]
    extra = get(_ML_DIST_REFS, r.distribution, Symbol[])
    refs(io, unique(vcat(base, extra)); format=format)
end

function refs(io::IO, r::NonGaussianGMMResult; format::Symbol=get_display_backend())
    base = _TYPE_REFS[:NonGaussianGMMResult]
    refs(io, base; format=format)
end

# Heteroskedastic types (concrete type dispatch, no method field)
refs(io::IO, ::MarkovSwitchingSVARResult; kw...) = refs(io, _TYPE_REFS[:MarkovSwitchingSVARResult]; kw...)
refs(io::IO, ::GARCHSVARResult; kw...) = refs(io, _TYPE_REFS[:GARCHSVARResult]; kw...)
refs(io::IO, ::SmoothTransitionSVARResult; kw...) = refs(io, _TYPE_REFS[:SmoothTransitionSVARResult]; kw...)
refs(io::IO, ::ExternalVolatilitySVARResult; kw...) = refs(io, _TYPE_REFS[:ExternalVolatilitySVARResult]; kw...)
refs(io::IO, ::LewisTVVResult; kw...) = refs(io, _TYPE_REFS[:LewisTVVResult]; kw...)
refs(io::IO, ::SVSVARResult; kw...) = refs(io, _TYPE_REFS[:SVSVARResult]; kw...)

# Identifiability test result
refs(io::IO, ::IdentifiabilityTestResult; kw...) = refs(io, [:lanne_meitz_saikkonen2017]; kw...)

# Time series filters
refs(io::IO, ::HPFilterResult; kw...) = refs(io, _TYPE_REFS[:HPFilterResult]; kw...)
refs(io::IO, ::HamiltonFilterResult; kw...) = refs(io, _TYPE_REFS[:HamiltonFilterResult]; kw...)
refs(io::IO, ::BeveridgeNelsonFilterResult; kw...) = refs(io, _TYPE_REFS[:BeveridgeNelsonFilterResult]; kw...)
refs(io::IO, ::BaxterKingFilterResult; kw...) = refs(io, _TYPE_REFS[:BaxterKingFilterResult]; kw...)
refs(io::IO, ::BoostedHPFilterResult; kw...) = refs(io, _TYPE_REFS[:BoostedHPFilterResult]; kw...)
refs(io::IO, ::X13FilterResult; kw...) = refs(io, _TYPE_REFS[:X13FilterResult]; kw...)

# Model comparison tests
refs(io::IO, ::LRTestResult; kw...) = refs(io, _TYPE_REFS[:LRTestResult]; kw...)
refs(io::IO, ::LMTestResult; kw...) = refs(io, _TYPE_REFS[:LMTestResult]; kw...)

# Granger causality
refs(io::IO, ::GrangerCausalityResult; kw...) = refs(io, _TYPE_REFS[:GrangerCausalityResult]; kw...)

# Panel VAR
refs(io::IO, ::PVARModel; kw...) = refs(io, _TYPE_REFS[:PVARModel]; kw...)
refs(io::IO, ::PVARStability; kw...) = refs(io, _TYPE_REFS[:PVARStability]; kw...)
refs(io::IO, ::PVARTestResult; kw...) = refs(io, _TYPE_REFS[:PVARTestResult]; kw...)

# DiD / Event Study
refs(io::IO, ::DIDResult; kw...) = refs(io, _TYPE_REFS[:DIDResult]; kw...)
refs(io::IO, ::EventStudyLP; kw...) = refs(io, _TYPE_REFS[:EventStudyLP]; kw...)
refs(io::IO, ::LPDiDResult; kw...) = refs(io, _TYPE_REFS[:LPDiDResult]; kw...)
refs(io::IO, ::BaconDecomposition; kw...) = refs(io, _TYPE_REFS[:BaconDecomposition]; kw...)
refs(io::IO, ::PretrendTestResult; kw...) = refs(io, _TYPE_REFS[:PretrendTestResult]; kw...)
refs(io::IO, ::NegativeWeightResult; kw...) = refs(io, _TYPE_REFS[:NegativeWeightResult]; kw...)
refs(io::IO, ::HonestDiDResult; kw...) = refs(io, _TYPE_REFS[:HonestDiDResult]; kw...)

# Data containers (use source_refs field)
function refs(io::IO, d::AbstractMacroData; format::Symbol=get_display_backend())
    isempty(d.source_refs) && throw(ArgumentError(
        "No source references attached to this data object. Set source_refs at construction or use load_example()."))
    refs(io, d.source_refs; format=format)
end

# Nowcasting types
refs(io::IO, ::NowcastDFM; kw...) = refs(io, _TYPE_REFS[:NowcastDFM]; kw...)
refs(io::IO, ::NowcastBVAR; kw...) = refs(io, _TYPE_REFS[:NowcastBVAR]; kw...)
refs(io::IO, ::NowcastBridge; kw...) = refs(io, _TYPE_REFS[:NowcastBridge]; kw...)
refs(io::IO, ::NowcastResult; kw...) = refs(io, _TYPE_REFS[:NowcastResult]; kw...)
refs(io::IO, ::NowcastNews; kw...) = refs(io, _TYPE_REFS[:NowcastNews]; kw...)

# DSGE types
refs(io::IO, ::DSGESolution; kw...) = refs(io, _TYPE_REFS[:DSGESolution]; kw...)
refs(io::IO, ::DSGEEstimation; kw...) = refs(io, _TYPE_REFS[:DSGEEstimation]; kw...)
refs(io::IO, ::PerfectForesightPath; kw...) = refs(io, _TYPE_REFS[:PerfectForesightPath]; kw...)
refs(io::IO, ::_CompiledSpec; kw...) = refs(io, _TYPE_REFS[:Economy]; kw...)
refs(io::IO, ::Economy; kw...) = refs(io, _TYPE_REFS[:Economy]; kw...)
refs(io::IO, ::EconomySteadyState; kw...) = refs(io, _TYPE_REFS[:Economy]; kw...)
refs(io::IO, ::PerturbationSolution; kw...) = refs(io, _TYPE_REFS[:PerturbationSolution]; kw...)
refs(io::IO, ::ProjectionSolution; kw...) = refs(io, _TYPE_REFS[:ProjectionSolution]; kw...)
refs(io::IO, ::QuantileRegModel; kw...) = refs(io, _TYPE_REFS[:QuantileRegModel]; kw...)
refs(io::IO, ::LinearDSGE; kw...) = refs(io, _TYPE_REFS[:LinearDSGE]; kw...)

# Bayesian DSGE
refs(io::IO, ::BayesianDSGE; kw...) = refs(io, _TYPE_REFS[:BayesianDSGE]; kw...)

# OccBin types
refs(io::IO, ::OccBinSolution; kw...) = refs(io, _TYPE_REFS[:OccBinSolution]; kw...)
refs(io::IO, ::OccBinIRF; kw...) = refs(io, _TYPE_REFS[:OccBinIRF]; kw...)

# Structural break types
refs(io::IO, ::AndrewsResult; kw...) = refs(io, _TYPE_REFS[:AndrewsResult]; kw...)
refs(io::IO, ::BaiPerronResult; kw...) = refs(io, _TYPE_REFS[:BaiPerronResult]; kw...)

# Panel unit root types
refs(io::IO, ::PANICResult; kw...) = refs(io, _TYPE_REFS[:PANICResult]; kw...)
refs(io::IO, ::PesaranCIPSResult; kw...) = refs(io, _TYPE_REFS[:PesaranCIPSResult]; kw...)
refs(io::IO, ::MoonPerronResult; kw...) = refs(io, _TYPE_REFS[:MoonPerronResult]; kw...)
# First-generation panel unit root tests (EV-20, #428)
refs(io::IO, ::LLCResult; kw...) = refs(io, _TYPE_REFS[:LLCResult]; kw...)
refs(io::IO, ::IPSResult; kw...) = refs(io, _TYPE_REFS[:IPSResult]; kw...)
refs(io::IO, ::BreitungPanelResult; kw...) = refs(io, _TYPE_REFS[:BreitungPanelResult]; kw...)
refs(io::IO, ::FisherPanelResult; kw...) = refs(io, _TYPE_REFS[:FisherPanelResult]; kw...)
refs(io::IO, ::HadriResult; kw...) = refs(io, _TYPE_REFS[:HadriResult]; kw...)
# Panel cointegration tests (EV-21, #429)
refs(io::IO, ::PedroniResult; kw...) = refs(io, _TYPE_REFS[:PedroniResult]; kw...)
refs(io::IO, ::KaoResult; kw...) = refs(io, _TYPE_REFS[:KaoResult]; kw...)
refs(io::IO, ::WesterlundResult; kw...) = refs(io, _TYPE_REFS[:WesterlundResult]; kw...)
refs(io::IO, ::DumitrescuHurlinResult; kw...) = refs(io, _TYPE_REFS[:DumitrescuHurlinResult]; kw...)
# EDF goodness-of-fit battery (EV-26, #434)
refs(io::IO, ::EDFTestResult; kw...) = refs(io, _TYPE_REFS[:EDFTestResult]; kw...)
# BDS independence test (EV-28, #436)
refs(io::IO, ::BDSResult; kw...) = refs(io, _TYPE_REFS[:BDSResult]; kw...)
refs(io::IO, ::FisherJohansenResult; kw...) = refs(io, _TYPE_REFS[:FisherJohansenResult]; kw...)
# Equality-of-distribution + rank-correlation battery (EV-34, #442)
refs(io::IO, ::EqualityTestResult; kw...) = refs(io, _TYPE_REFS[:EqualityTestResult]; kw...)
refs(io::IO, ::CorTestResult; kw...) = refs(io, _TYPE_REFS[:CorTestResult]; kw...)
# Explosive / rational-bubble detection (EV-30, #438)
refs(io::IO, ::BubbleResult; kw...) = refs(io, _TYPE_REFS[:BubbleResult]; kw...)
# Residual-based / parameter-stability cointegration tests (EV-11, #419)
refs(io::IO, ::EngleGrangerResult; kw...) = refs(io, _TYPE_REFS[:EngleGrangerResult]; kw...)
refs(io::IO, ::PhillipsOuliarisResult; kw...) = refs(io, _TYPE_REFS[:PhillipsOuliarisResult]; kw...)
refs(io::IO, ::HansenInstabilityResult; kw...) = refs(io, _TYPE_REFS[:HansenInstabilityResult]; kw...)
refs(io::IO, ::ParkAddedResult; kw...) = refs(io, _TYPE_REFS[:ParkAddedResult]; kw...)
# Variance-ratio / random-walk tests (EV-27, #435)
refs(io::IO, ::VarianceRatioResult; kw...) = refs(io, _TYPE_REFS[:VarianceRatioResult]; kw...)
# Seasonal unit roots (HEGY) + ERS point-optimal test (EV-29, #437)
refs(io::IO, ::HEGYResult; kw...) = refs(io, _TYPE_REFS[:HEGYResult]; kw...)
refs(io::IO, ::ERSResult; kw...) = refs(io, _TYPE_REFS[:ERSResult]; kw...)

# Factor break types
refs(io::IO, ::FactorBreakResult; kw...) = refs(io, _TYPE_REFS[:FactorBreakResult]; kw...)

# Cross-sectional models
# IV k-class (LIML/Fuller) models additionally cite Anderson-Rubin, Fuller, Bekker (EV-36, #444).
refs(io::IO, m::RegModel; kw...) = refs(io,
    m.method == :iv ?
        (m.kappa_hat !== nothing ?
            [:wooldridge2010, :white1980, :staiger_stock1997, :anderson_rubin1949, :fuller1977, :bekker1994] :
            [:wooldridge2010, :white1980, :staiger_stock1997]) :
        [:wooldridge2010, :white1980]; kw...)
refs(io::IO, ::LogitModel; kw...) = refs(io, _TYPE_REFS[:LogitModel]; kw...)
refs(io::IO, ::ProbitModel; kw...) = refs(io, _TYPE_REFS[:ProbitModel]; kw...)
refs(io::IO, ::MarginalEffects; kw...) = refs(io, _TYPE_REFS[:MarginalEffects]; kw...)
# Stability & influence diagnostics (EV-32, #440)
refs(io::IO, r::StabilityResult; kw...) = refs(io, r.kind == :cusumsq ?
    [:brown_durbin_evans1975, :edgerton_wells1994] : [:brown_durbin_evans1975]; kw...)
refs(io::IO, ::InfluenceStats; kw...) = refs(io, _TYPE_REFS[:InfluenceStats]; kw...)
# Penalized regression (EV-03, #411): reference set depends on the fitted variant.
function refs(io::IO, m::PenalizedRegModel; kw...)
    ks = m.alpha == 1 ? [:tibshirani1996, :friedman2010] :
         m.alpha == 0 ? [:hoerl_kennard1970, :friedman2010] :
                        [:zou_hastie2005, :friedman2010]
    m.adaptive && push!(ks, :zou2006)
    m.post && push!(ks, :belloni_chernozhukov2013)
    refs(io, ks; kw...)
end

# Variable selection — stepwise / best-subset / GETS (EV-04, #412)
refs(io::IO, ::SelectionResult; kw...) = refs(io, _TYPE_REFS[:SelectionResult]; kw...)

# Censored / truncated regression (EV-17, #425)
refs(io::IO, ::PoissonModel; kw...) = refs(io, _TYPE_REFS[:PoissonModel]; kw...)
refs(io::IO, ::NegBinModel; kw...) = refs(io, _TYPE_REFS[:NegBinModel]; kw...)
refs(io::IO, ::DispersionTest; kw...) = refs(io, _TYPE_REFS[:DispersionTest]; kw...)
refs(io::IO, ::TobitModel; kw...) = refs(io, _TYPE_REFS[:TobitModel]; kw...)
refs(io::IO, ::TruncRegModel; kw...) = refs(io, _TYPE_REFS[:TruncRegModel]; kw...)
refs(io::IO, ::HeckmanModel; kw...) = refs(io, _TYPE_REFS[:HeckmanModel]; kw...)  # EV-18 (#426)
refs(io::IO, ::RobustRegModel; kw...) = refs(io, _TYPE_REFS[:RobustRegModel]; kw...)  # EV-40 (#448)
refs(io::IO, ::SURModel; kw...) = refs(io, _TYPE_REFS[:SURModel]; kw...)  # EV-35 (#443)
refs(io::IO, ::ThreeSLSModel; kw...) = refs(io, _TYPE_REFS[:ThreeSLSModel]; kw...)  # EV-35 (#443)
refs(io::IO, ::CointRegModel; kw...) = refs(io, _TYPE_REFS[:CointRegModel]; kw...)  # EV-10 (#418)
refs(io::IO, ::PanelCointRegModel; kw...) = refs(io, _TYPE_REFS[:PanelCointRegModel]; kw...)  # EV-22 (#430)

# Ordered & Multinomial models
refs(io::IO, ::OrderedLogitModel; kw...) = refs(io, _TYPE_REFS[:OrderedLogitModel]; kw...)
refs(io::IO, ::OrderedProbitModel; kw...) = refs(io, _TYPE_REFS[:OrderedProbitModel]; kw...)
refs(io::IO, ::MultinomialLogitModel; kw...) = refs(io, _TYPE_REFS[:MultinomialLogitModel]; kw...)

# Panel regression
function refs(io::IO, m::PanelRegModel; format::Symbol=get_display_backend())
    base = [:baltagi2021, :wooldridge2010]
    if m.method == :re
        push!(base, :mundlak1978)
    elseif m.method == :cre
        push!(base, :mundlak1978)
    end
    refs(io, unique(base); format=format)
end
function refs(io::IO, m::PanelIVModel; format::Symbol=get_display_backend())
    base = [:baltagi2021, :wooldridge2010]
    if m.method == :hausman_taylor
        push!(base, :hausman_taylor1981)
    end
    refs(io, unique(base); format=format)
end
refs(io::IO, ::PanelLogitModel; kw...) = refs(io, _TYPE_REFS[:PanelLogitModel]; kw...)
refs(io::IO, ::PanelProbitModel; kw...) = refs(io, _TYPE_REFS[:PanelProbitModel]; kw...)
refs(io::IO, ::PanelTestResult; kw...) = refs(io, _TYPE_REFS[:PanelTestResult]; kw...)

# OLS residual diagnostics (EV-31, #439): pick the reference(s) matching the test.
function refs(io::IO, r::RegDiagnosticResult; kw...)
    nm = r.test_name
    ks = startswith(nm, "White")            ? [:white1980] :
         startswith(nm, "Breusch-Pagan")    ? [:breusch_pagan1979, :koenker1981] :
         startswith(nm, "Glejser")          ? [:glejser1969] :
         startswith(nm, "Harvey")           ? [:harvey1976] :
         startswith(nm, "Breusch-Godfrey")  ? [:breusch1978, :godfrey1978] :
         startswith(nm, "Ramsey")           ? [:ramsey1969] :
         startswith(nm, "Chow")             ? [:chow1960] :
                                              _TYPE_REFS[:RegDiagnosticResult]
    refs(io, ks; kw...)
end

# Forecast evaluation & combination (EV-39, #447)
refs(io::IO, ::ForecastEvaluation; kw...) = refs(io, _TYPE_REFS[:ForecastEvaluation]; kw...)
refs(io::IO, ::DMTestResult; kw...) = refs(io, _TYPE_REFS[:DMTestResult]; kw...)
refs(io::IO, ::ClarkWestResult; kw...) = refs(io, _TYPE_REFS[:ClarkWestResult]; kw...)
refs(io::IO, ::MincerZarnowitzResult; kw...) = refs(io, _TYPE_REFS[:MincerZarnowitzResult]; kw...)
refs(io::IO, ::ForecastEncompassingResult; kw...) = refs(io, _TYPE_REFS[:ForecastEncompassingResult]; kw...)
refs(io::IO, ::ForecastCombination; kw...) = refs(io, _TYPE_REFS[:ForecastCombination]; kw...)

# --- Policy counterfactuals (CF-21, #401) ---
refs(io::IO, ::PolicyCausalEffects; kw...) = refs(io, _TYPE_REFS[:PolicyCausalEffects]; kw...)
refs(io::IO, ::PolicyCounterfactual; kw...) = refs(io, _TYPE_REFS[:PolicyCounterfactual]; kw...)
refs(io::IO, ::CounterfactualMoments; kw...) = refs(io, _TYPE_REFS[:CounterfactualMoments]; kw...)
refs(io::IO, ::OPPResult; kw...) = refs(io, _TYPE_REFS[:OPPResult]; kw...)
refs(io::IO, ::ConstrainedOPPResult; kw...) = refs(io, _TYPE_REFS[:OPPResult]; kw...)
refs(io::IO, ::OPPSequence; kw...) = refs(io, _TYPE_REFS[:OPPSequence]; kw...)
refs(io::IO, ::ModelBankMember; kw...) = refs(io, _TYPE_REFS[:ModelBankMember]; kw...)
refs(io::IO, ::SpanningDiagnostic; kw...) = refs(io, _TYPE_REFS[:SpanningDiagnostic]; kw...)
refs(io::IO, ::ForecastSufficiency; kw...) = refs(io, _TYPE_REFS[:ForecastSufficiency]; kw...)
refs(io::IO, ::CounterfactualHistory; kw...) = refs(io, _TYPE_REFS[:CounterfactualHistory]; kw...)
refs(io::IO, ::PolicyForecast; kw...) = refs(io, _TYPE_REFS[:OPPResult]; kw...)
refs(io::IO, ::PolicyLoss; kw...) = refs(io, _TYPE_REFS[:OPPResult]; kw...)
refs(io::IO, ::BaselinePath; kw...) = refs(io, _TYPE_REFS[:PolicyCounterfactual]; kw...)
refs(io::IO, ::PolicyRule; kw...) = refs(io, _TYPE_REFS[:PolicyCounterfactual]; kw...)
refs(io::IO, ::WoldRepresentation; kw...) = refs(io, _TYPE_REFS[:CounterfactualMoments]; kw...)
refs(io::IO, ::ModestyDiagnostic; kw...) = refs(io, _TYPE_REFS[:PolicyCounterfactual]; kw...)
refs(io::IO, ::LucasWedgeDecomposition; kw...) = refs(io, _TYPE_REFS[:PolicyCounterfactual]; kw...)

# --- Wave-2 v1.1.0 (#902, #909, #917, #922) ---
refs(io::IO, ::LMSSVARResult; kw...) = refs(io, _TYPE_REFS[:LMSSVARResult]; kw...)
refs(io::IO, ::ABCDSystem; kw...) = refs(io, _TYPE_REFS[:ABCDSystem]; kw...)
refs(io::IO, ::RationalInattentionProblem; kw...) = refs(io, _TYPE_REFS[:RationalInattentionProblem]; kw...)
refs(io::IO, ::SimsKalmanSolution; kw...) = refs(io, _TYPE_REFS[:SimsKalmanSolution]; kw...)
refs(io::IO, ::RIDiscreteChoiceSolution; kw...) = refs(io, _TYPE_REFS[:RIDiscreteChoiceSolution]; kw...)
refs(io::IO, ::RIIIADiagnostic; kw...) = refs(io, _TYPE_REFS[:RIIIADiagnostic]; kw...)
refs(io::IO, ::RILogitModel; kw...) = refs(io, _TYPE_REFS[:RILogitModel]; kw...)

# --- Wave-3 v1.1.0 (#886, #895, #903, #905, #910, #911, #918) ---
refs(io::IO, ::QFMICResult; kw...) = refs(io, _TYPE_REFS[:QFMICResult]; kw...)
refs(io::IO, ::OnatskiQTestResult; kw...) = refs(io, _TYPE_REFS[:OnatskiQTestResult]; kw...)
refs(io::IO, ::AhnHorensteinResult; kw...) = refs(io, _TYPE_REFS[:AhnHorensteinResult]; kw...)
refs(io::IO, ::OnatskiEDResult; kw...) = refs(io, _TYPE_REFS[:OnatskiEDResult]; kw...)
refs(io::IO, ::SVARHypothesisTest; kw...) = refs(io, _TYPE_REFS[:SVARHypothesisTest]; kw...)
refs(io::IO, ::NonGaussianDiagnostics; kw...) = refs(io, _TYPE_REFS[:NonGaussianDiagnostics]; kw...)
refs(io::IO, ::SVARMAModel; kw...) = refs(io, _TYPE_REFS[:SVARMAModel]; kw...)
refs(io::IO, ::InvertibilityResult; kw...) = refs(io, _TYPE_REFS[:InvertibilityResult]; kw...)
refs(io::IO, ::InnovationsRepresentation; kw...) = refs(io, _TYPE_REFS[:InnovationsRepresentation]; kw...)
refs(io::IO, ::DynamicRISolution; kw...) = refs(io, _TYPE_REFS[:DynamicRISolution]; kw...)

# --- Wave-4 v1.1.0 (#887, #888, #896, #897, #904, #907, #912, #913, #920, #921) ---
refs(io::IO, ::QuantileFactorGrid; kw...) = refs(io, _TYPE_REFS[:QuantileFactorGrid]; kw...)
refs(io::IO, ::QFMSpanningResult; kw...) = refs(io, _TYPE_REFS[:QFMSpanningResult]; kw...)
refs(io::IO, ::QFMLoadingConstancyTest; kw...) = refs(io, _TYPE_REFS[:QFMLoadingConstancyTest]; kw...)
refs(io::IO, ::QuantileFactorPanelModel; kw...) = refs(io, _TYPE_REFS[:QuantileFactorPanelModel]; kw...)
refs(io::IO, ::CointegratedGDFM; kw...) = refs(io, _TYPE_REFS[:CointegratedGDFM]; kw...)
refs(io::IO, ::BandPassGDFMResult; kw...) = refs(io, _TYPE_REFS[:BandPassGDFMResult]; kw...)
refs(io::IO, ::EurocoinResult; kw...) = refs(io, _TYPE_REFS[:EurocoinResult]; kw...)
refs(io::IO, ::SpectralFEVDResult; kw...) = refs(io, _TYPE_REFS[:SpectralFEVDResult]; kw...)
refs(io::IO, ::LanneLuotoGMMResult; kw...) = refs(io, _TYPE_REFS[:LanneLuotoGMMResult]; kw...)
refs(io::IO, ::GMMMomentSelectionResult; kw...) = refs(io, _TYPE_REFS[:GMMMomentSelectionResult]; kw...)
refs(io::IO, ::FundamentalnessTestResult; kw...) = refs(io, _TYPE_REFS[:FundamentalnessTestResult]; kw...)
refs(io::IO, ::SufficientInformationTestResult; kw...) = refs(io, _TYPE_REFS[:SufficientInformationTestResult]; kw...)
refs(io::IO, ::ShockRecoverabilityResult; kw...) = refs(io, _TYPE_REFS[:ShockRecoverabilityResult]; kw...)
refs(io::IO, ::DSGEVARIRFAudit; kw...) = refs(io, _TYPE_REFS[:DSGEVARIRFAudit]; kw...)
refs(io::IO, ::ObservableSearchResult; kw...) = refs(io, _TYPE_REFS[:ObservableSearchResult]; kw...)
refs(io::IO, ::RIEstimationResult; kw...) = refs(io, _TYPE_REFS[:RIEstimationResult]; kw...)
refs(io::IO, ::CGTestResult; kw...) = refs(io, _TYPE_REFS[:CGTestResult]; kw...)
refs(io::IO, ::MultiBlockRIProblem; kw...) = refs(io, _TYPE_REFS[:MWAttentionResult]; kw...)
refs(io::IO, ::MultiBlockRISolution; kw...) = refs(io, _TYPE_REFS[:MWAttentionResult]; kw...)

# --- Wave-5 v1.1.0 (#889, #890, #898, #899, #914) ---
refs(io::IO, ::GrowthAtRiskResult; kw...) = refs(io, _TYPE_REFS[:GrowthAtRiskResult]; kw...)
refs(io::IO, ::QuantileVARModel; kw...) = refs(io, _TYPE_REFS[:QuantileVARModel]; kw...)
refs(io::IO, ::QuantileImpulseResponse; kw...) = refs(io, _TYPE_REFS[:QuantileImpulseResponse]; kw...)
refs(io::IO, ::QuantileFAVAR; kw...) = refs(io, _TYPE_REFS[:QuantileFAVAR]; kw...)
refs(io::IO, ::VBQuantileFAVARPosterior; kw...) = refs(io, _TYPE_REFS[:VBQuantileFAVARPosterior]; kw...)
refs(io::IO, ::TimeVaryingGDFM; kw...) = refs(io, _TYPE_REFS[:TimeVaryingGDFM]; kw...)
refs(io::IO, ::GDFMNowcastResult; kw...) = refs(io, _TYPE_REFS[:GDFMNowcastResult]; kw...)
refs(io::IO, ::DSGEVARPrior; kw...) = refs(io, _TYPE_REFS[:DSGEVARPrior]; kw...)
refs(io::IO, ::DSGEVARLambdaProfile; kw...) = refs(io, _TYPE_REFS[:DSGEVARLambdaProfile]; kw...)
refs(io::IO, ::DSGEVARPosterior; kw...) = refs(io, _TYPE_REFS[:DSGEVARPosterior]; kw...)

# --- Wave-6 v1.1.0 (#923) ---
refs(io::IO, ::SteadyStateKalman; kw...) = refs(io, _TYPE_REFS[:SteadyStateKalman]; kw...)

# --- Structural Macroeconomics Extensions (Epstein-Zin, Sticky/Dispersed Info, Sovereign Default) ---
refs(io::IO, ::StochasticSteadyState; kw...) = refs(io, _TYPE_REFS[:StochasticSteadyState]; kw...)
refs(io::IO, ::AssetPricingMoments; kw...) = refs(io, _TYPE_REFS[:AssetPricingMoments]; kw...)
refs(io::IO, ::StickyInfoSolution; kw...) = refs(io, _TYPE_REFS[:StickyInfoSolution]; kw...)
refs(io::IO, ::GERISolution; kw...) = refs(io, _TYPE_REFS[:GERISolution]; kw...)
refs(io::IO, ::DispersedInfoSolution; kw...) = refs(io, _TYPE_REFS[:DispersedInfoSolution]; kw...)
refs(io::IO, ::SovereignDefaultSolution; kw...) = refs(io, _TYPE_REFS[:SovereignDefaultSolution]; kw...)
refs(io::IO, ::SovereignMoments; kw...) = refs(io, _TYPE_REFS[:SovereignMoments]; kw...)
refs(io::IO, ::DebtLafferCurve; kw...) = refs(io, _TYPE_REFS[:DebtLafferCurve]; kw...)
refs(io::IO, ::SovereignEventStudy; kw...) = refs(io, _TYPE_REFS[:SovereignEventStudy]; kw...)

# --- Empirical Inference, Diagnostics, Unit-Root, Break & Spectral Coverage ---
refs(io::IO, ::WildClusterBootstrap; kw...) = refs(io, _TYPE_REFS[:WildClusterBootstrap]; kw...)
refs(io::IO, ::AndersonRubinTest; kw...) = refs(io, _TYPE_REFS[:AndersonRubinTest]; kw...)
refs(io::IO, ::AndersonRubinCI; kw...) = refs(io, _TYPE_REFS[:AndersonRubinCI]; kw...)
refs(io::IO, ::ArellanoBondARTestResult; kw...) = refs(io, _TYPE_REFS[:ArellanoBondARTestResult]; kw...)
refs(io::IO, ::BrantTestResult; kw...) = refs(io, _TYPE_REFS[:BrantTestResult]; kw...)
refs(io::IO, ::HausmanIIAResult; kw...) = refs(io, _TYPE_REFS[:HausmanIIAResult]; kw...)
refs(io::IO, ::HansenJTestResult; kw...) = refs(io, _TYPE_REFS[:HansenJTestResult]; kw...)
refs(io::IO, ::MontielOleaPfluegerF; kw...) = refs(io, _TYPE_REFS[:MontielOleaPfluegerF]; kw...)
refs(io::IO, ::LPIVARBand; kw...) = refs(io, _TYPE_REFS[:LPIVARBand]; kw...)
refs(io::IO, ::RDDResult; kw...) = refs(io, _TYPE_REFS[:RDDResult]; kw...)
refs(io::IO, ::MultinomialMarginalEffects; kw...) = refs(io, _TYPE_REFS[:MultinomialMarginalEffects]; kw...)
refs(io::IO, ::OddsRatio; kw...) = refs(io, _TYPE_REFS[:OddsRatio]; kw...)
refs(io::IO, ::DFGLSResult; kw...) = refs(io, _TYPE_REFS[:DFGLSResult]; kw...)
refs(io::IO, ::LMUnitRootResult; kw...) = refs(io, _TYPE_REFS[:LMUnitRootResult]; kw...)
refs(io::IO, ::ADF2BreakResult; kw...) = refs(io, _TYPE_REFS[:ADF2BreakResult]; kw...)
refs(io::IO, ::FourierADFResult; kw...) = refs(io, _TYPE_REFS[:FourierADFResult]; kw...)
refs(io::IO, ::FourierKPSSResult; kw...) = refs(io, _TYPE_REFS[:FourierKPSSResult]; kw...)
refs(io::IO, ::GregoryHansenResult; kw...) = refs(io, _TYPE_REFS[:GregoryHansenResult]; kw...)
refs(io::IO, ::STARLinearityTest; kw...) = refs(io, _TYPE_REFS[:STARLinearityTest]; kw...)
refs(io::IO, ::NyblomTestResult; kw...) = refs(io, _TYPE_REFS[:NyblomTestResult]; kw...)
refs(io::IO, ::SignBiasTestResult; kw...) = refs(io, _TYPE_REFS[:SignBiasTestResult]; kw...)
refs(io::IO, ::BartlettWhiteNoiseResult; kw...) = refs(io, _TYPE_REFS[:BartlettWhiteNoiseResult]; kw...)
refs(io::IO, ::FisherTestResult; kw...) = refs(io, _TYPE_REFS[:FisherTestResult]; kw...)
refs(io::IO, ::LjungBoxResult; kw...) = refs(io, _TYPE_REFS[:LjungBoxResult]; kw...)
refs(io::IO, ::BoxPierceResult; kw...) = refs(io, _TYPE_REFS[:BoxPierceResult]; kw...)
refs(io::IO, ::DurbinWatsonResult; kw...) = refs(io, _TYPE_REFS[:DurbinWatsonResult]; kw...)
# Data / Missingness / MI types already defined in data/references.toml [type_refs]
refs(io::IO, ::MultipleImputationData; kw...) = refs(io, _TYPE_REFS[:MultipleImputationData]; kw...)
refs(io::IO, ::ImputationResult; kw...) = refs(io, _TYPE_REFS[:ImputationResult]; kw...)
refs(io::IO, ::MissingDiagnostic; kw...) = refs(io, _TYPE_REFS[:MissingDiagnostic]; kw...)
refs(io::IO, ::OutlierDiagnostic; kw...) = refs(io, _TYPE_REFS[:OutlierDiagnostic]; kw...)
refs(io::IO, ::RaggedEdgeSummary; kw...) = refs(io, _TYPE_REFS[:RaggedEdgeSummary]; kw...)
refs(io::IO, ::MCARTestResult; kw...) = refs(io, _TYPE_REFS[:MCARTestResult]; kw...)
refs(io::IO, ::MIPooledModel; kw...) = refs(io, _TYPE_REFS[:MIPooledModel]; kw...)
refs(io::IO, ::MIWaldTestResult; kw...) = refs(io, _TYPE_REFS[:MIWaldTestResult]; kw...)

# --- Convenience: stdout fallback ---
# One-arg form prints to stdout (matching report()), so bare `refs(m)` in the
# REPL or Documenter @example renders the bibliography rather than an escaped
# String literal (#530). Use `sprint(refs, x)` when a String is needed.
function refs(x; kw...)
    refs(stdout, x; kw...)
    nothing
end


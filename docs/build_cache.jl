#!/usr/bin/env julia
# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Parallel content-hashed documentation block runner, BibTeX syncer, and
# Documenter 1.17 cached expander plugin (DOCS-02 / #1014).
#
# Usage:
#   julia --project=docs docs/build_cache.jl                # warm .doccache/ in parallel
#   julia --project=docs docs/build_cache.jl --verify [md…] # re-execute & verify all blocks
#   julia --project=docs docs/build_cache.jl --sync-bib     # sync docs/src/references.bib
#   julia --project=docs docs/build_cache.jl --clean        # remove docs/.doccache/

using Distributed
using Documenter
using IOCapture
using JLD2
using SHA
using TOML

const BC_DOCS_DIR  = @__DIR__
const BC_ROOT_DIR  = normpath(joinpath(BC_DOCS_DIR, ".."))
const BC_SRC_DOCS  = joinpath(BC_DOCS_DIR, "src")
const BC_CACHE_DIR = joinpath(BC_DOCS_DIR, ".doccache")
const BC_CACHE_VER = "v2.0-doccache-3"

const _BC_WARN_RE = r"(?:^|\n)\s*(?:┌\s*Warning:|Warning:)"
const _BC_UNCONVERGED_RE = r"^\s*Converged\s+No\s*$|(?:\s{2,}|^\s*)Converged:?\s+No(?:\s{2,}|\s*$)"m

const BC_BLOCK_CAP_SEC = parse(Float64, get(ENV, "DOCS_BLOCK_CAP_SEC", "3.0"))

# -----------------------------------------------------------------------------
# 1. Programmatic BibTeX Sync (data/references.toml -> docs/src/references.bib)
# -----------------------------------------------------------------------------

function _bib_escape_val(s::AbstractString)
    # Collapse internal newlines and normalize BibTeX whitespace cleanly
    return replace(strip(String(s)), r"\s+" => " ")
end

function _bib_escape_tex(s::AbstractString)
    v = _bib_escape_val(s)
    v = replace(v, r"(?<!\\)&" => "\\&")
    v = replace(v, r"(?<!\\)%" => "\\%")
    v = replace(v, r"(?<!\\)#" => "\\#")
    v = replace(v, r"(?<!\\)_" => "\\_")
    return v
end

function _bib_normalize_authors(s::AbstractString)
    parts = split(_bib_escape_tex(s), " and ")
    fixed = map(parts) do p
        segs = strip.(split(p, ","))
        if length(segs) == 3 && occursin(r"^(?:Jr\.?|Sr\.?|II|III|IV)$", segs[3])
            # BibTeX 3-part format is `Last, Jr, First`
            return "$(segs[1]), $(segs[3]), $(segs[2])"
        end
        return strip(p)
    end
    return join(fixed, " and ")
end

function sync_references_bib!(;
    toml_path::AbstractString=joinpath(BC_ROOT_DIR, "data", "references.toml"),
    bib_path::AbstractString=joinpath(BC_SRC_DOCS, "references.bib"),
    force::Bool=false,
)
    if !force && isfile(bib_path) && isfile(toml_path) && mtime(bib_path) >= mtime(toml_path)
        return 0
    end
    raw = TOML.parsefile(toml_path)
    refs = get(raw, "references", Dict{String,Any}())
    keys_sorted = sort(collect(keys(refs)))

    io = IOBuffer()
    println(io, "% Auto-generated from data/references.toml by docs/build_cache.jl — do not edit by hand.")
    println(io)
    for k in keys_sorted
        entry = refs[k]
        etype = lowercase(strip(string(get(entry, "entry_type", "article"))))
        etype in ("article", "book", "incollection", "techreport", "misc", "inproceedings") || (etype = "misc")
        println(io, "@$(etype){$(k),")

        authors = _bib_normalize_authors(string(get(entry, "authors", "")))
        title   = _bib_escape_tex(string(get(entry, "title", "")))
        year    = strip(string(get(entry, "year", "")))
        journal = _bib_escape_tex(string(get(entry, "journal", "")))
        volume  = _bib_escape_val(string(get(entry, "volume", "")))
        issue   = _bib_escape_val(string(get(entry, "issue", "")))
        pages   = _bib_escape_val(string(get(entry, "pages", "")))
        pub     = _bib_escape_tex(string(get(entry, "publisher", "")))
        isbn    = _bib_escape_val(string(get(entry, "isbn", "")))
        doi     = _bib_escape_val(string(get(entry, "doi", "")))

        fields = Pair{String,String}[]
        !isempty(authors) && push!(fields, "author" => "{$(authors)}")
        !isempty(title)   && push!(fields, "title" => "{{$(title)}}")
        if etype == "article"
            !isempty(journal) && push!(fields, "journal" => "{$(journal)}")
            !isempty(volume)  && push!(fields, "volume" => "{$(volume)}")
            !isempty(issue)   && push!(fields, "number" => "{$(issue)}")
            !isempty(pages)   && push!(fields, "pages" => "{$(pages)}")
        elseif etype == "incollection"
            bk = !isempty(journal) ? journal : pub
            !isempty(bk)      && push!(fields, "booktitle" => "{$(bk)}")
            !isempty(pub)     && push!(fields, "publisher" => "{$(pub)}")
            !isempty(pages)   && push!(fields, "pages" => "{$(pages)}")
        elseif etype == "book"
            !isempty(pub)     && push!(fields, "publisher" => "{$(pub)}")
            !isempty(volume)  && push!(fields, "volume" => "{$(volume)}")
        elseif etype == "techreport"
            inst = !isempty(pub) ? pub : (!isempty(journal) ? journal : "Working Paper")
            push!(fields, "institution" => "{$(inst)}")
            !isempty(journal) && journal != inst && push!(fields, "type" => "{$(journal)}")
            num = !isempty(volume) ? volume : issue
            !isempty(num) && push!(fields, "number" => "{$(num)}")
        end
        !isempty(year) && push!(fields, "year" => "{$(year)}")
        !isempty(isbn) && push!(fields, "isbn" => "{$(isbn)}")
        !isempty(doi)  && push!(fields, "doi" => "{$(doi)}")

        for (idx, (fk, fv)) in enumerate(fields)
            comma = idx < length(fields) ? "," : ""
            println(io, "  $(fk) = $(fv)$(comma)")
        end
        println(io, "}")
        println(io)
    end

    content = String(take!(io))
    if !isfile(bib_path) || read(bib_path, String) != content
        write(bib_path, content)
    end
    return length(keys_sorted)
end

# -----------------------------------------------------------------------------
# 2. Content Hashing & Executable Block Parser
# -----------------------------------------------------------------------------

struct ExecBlock
    kind::Symbol     # :setup | :example | :eval
    info::String     # raw fence info string (e.g. "@example var")
    group::String    # sandbox group name ("" if anonymous)
    continued::Bool
    code::String     # raw block body
    startline::Int
    endline::Int
end

struct CachedExampleOutput
    raw_code::String
    input_code::String
    outputs::Dict{String,String}
    elapsed::Float64
end

function compute_src_tree_hash()::String
    ctx = SHA.SHA256_CTX()
    SHA.update!(ctx, codeunits(BC_CACHE_VER))
    for sub in ("src", "data")
        base = joinpath(BC_ROOT_DIR, sub)
        isdir(base) || continue
        paths = String[]
        for (root, _, files) in walkdir(base), f in files
            (endswith(f, ".jl") || endswith(f, ".toml")) || continue
            push!(paths, joinpath(root, f))
        end
        sort!(paths)
        for p in paths
            SHA.update!(ctx, codeunits(relpath(p, BC_ROOT_DIR)))
            SHA.update!(ctx, UInt8[0x00])
            SHA.update!(ctx, read(p))
            SHA.update!(ctx, UInt8[0xff])
        end
    end
    return bytes2hex(SHA.digest!(ctx))
end

function parse_exec_blocks(mdfile::AbstractString)::Vector{ExecBlock}
    blocks = ExecBlock[]
    lines = readlines(mdfile)
    i = 1
    n = length(lines)
    while i <= n
        t = strip(lines[i])
        if startswith(t, "```")
            fence_indent = length(lines[i]) - length(lstrip(lines[i]))
            info = strip(t[4:end])
            m_se = match(r"^@(setup|example)(?:\s+([^\s;]+))?\s*(;.*)?$", info)
            is_ev = (info == "@eval")
            if m_se !== nothing || is_ev
                startline = i
                body = String[]
                i += 1
                while i <= n && !occursin(r"^\s*```\s*$", lines[i])
                    bline = lines[i]
                    if fence_indent > 0
                        k = min(fence_indent, length(bline) - length(lstrip(bline)))
                        bline = k > 0 ? bline[(k + 1):end] : bline
                    end
                    push!(body, bline)
                    i += 1
                end
                endline = min(i, n)
                code = join(body, "\n")
                if m_se !== nothing
                    kind = m_se.captures[1] == "setup" ? :setup : :example
                    grp = m_se.captures[2] === nothing ? "" : String(m_se.captures[2])
                    kw = m_se.captures[3] === nothing ? "" : String(m_se.captures[3])
                    cont = occursin(r"\bcontinued\s*=\s*true\b", kw)
                    push!(blocks, ExecBlock(kind, String(info), grp, cont, code, startline, endline))
                else
                    push!(blocks, ExecBlock(:eval, String(info), "", false, code, startline, endline))
                end
            end
        end
        i += 1
    end
    return blocks
end

function page_cache_key(src_hash::String, blocks::Vector{ExecBlock})::String
    ctx = SHA.SHA256_CTX()
    SHA.update!(ctx, codeunits(src_hash))
    for b in blocks
        (b.kind === :setup || b.kind === :example) || continue
        SHA.update!(ctx, UInt8[0x00])
        SHA.update!(ctx, codeunits(String(b.kind)))
        SHA.update!(ctx, UInt8[0x00])
        SHA.update!(ctx, codeunits(b.info))
        SHA.update!(ctx, UInt8[0x00])
        SHA.update!(ctx, codeunits(b.code))
    end
    return bytes2hex(SHA.digest!(ctx))
end

function collect_doc_pages(src_dir::AbstractString=BC_SRC_DOCS)::Vector{String}
    pages = String[]
    for (root, _, files) in walkdir(src_dir), f in files
        endswith(f, ".md") || continue
        push!(pages, joinpath(root, f))
    end
    return sort!(pages)
end

# -----------------------------------------------------------------------------
# 3. Single-Page Evaluator (Runs Identically on Workers or Main)
# -----------------------------------------------------------------------------

function _bc_droplines(code::String)::String
    out = String[]
    for line in split(code, "\n")
        occursin(r"#\s*hide\s*$", line) && continue
        push!(out, line)
    end
    return strip(join(out, "\n"), '\n')
end

function _bc_remove_sandbox(str::AbstractString, sandbox::Module)::String
    return String(replace(String(str), Regex("(Main\\.)?$(nameof(sandbox))") => "Main"))
end

function _bc_parse_toplevel_exprs(code::String, filename::String)
    parsed = Meta.parseall(code; filename=filename)
    exprs = Any[]
    if parsed isa Expr && parsed.head === :toplevel
        for a in parsed.args
            a isa LineNumberNode && continue
            if a isa Expr && a.head === :error
                throw(ErrorException("Parse error in $filename: $(a.args[1])"))
            end
            push!(exprs, a)
        end
    else
        push!(exprs, parsed)
    end
    return exprs
end

function _bc_extract_outputs(result, buffer::IOBuffer, sandbox::Module)::Dict{String,String}
    out = Dict{String,String}()
    s = _bc_remove_sandbox(Documenter.sanitise(buffer), sandbox)
    if result === nothing
        !isempty(s) && (out["text/plain"] = s)
        return out
    end
    raw = Base.invokelatest(Documenter.display_dict, result; context=:color => false)
    # Never dump 300 KB inline-D3 HTML into built pages when native PX SVG or text/plain exists
    is_plot = isdefined(Main, :MacroEconometricModels) &&
              isdefined(Main.MacroEconometricModels, :PlotOutput) &&
              (result isa Main.MacroEconometricModels.PlotOutput)
    for (mime, val) in raw
        ms = string(mime)
        if is_plot && ms == "text/html"
            continue
        end
        sval = val isa AbstractString ? String(val) : string(val)
        if ms == "text/plain"
            sval = _bc_remove_sandbox(sval, sandbox)
        end
        out[ms] = sval
    end
    if !isempty(s)
        if isempty(out)
            out["text/plain"] = s
        else
            out["__stdout__"] = s
        end
    end
    return out
end

function evaluate_page_to_cache(
    mdfile::String,
    cache_path::String,
    rel_page::String;
    verify_eval::Bool=false,
)
    blocks = parse_exec_blocks(mdfile)
    sandboxes = Dict{String,Module}()
    continued_buf = Dict{Symbol,String}()
    results = CachedExampleOutput[]
    slow_blocks = Tuple{String,Int,Float64}[]
    anon_idx = 0
    workdir = dirname(mdfile)

    for b in blocks
        if b.kind === :eval
            verify_eval || continue
            t0 = time()
            try
                mod = Module(gensym(:doc_eval))
                cd(workdir) do
                    for ex in _bc_parse_toplevel_exprs(b.code, rel_page)
                        Core.eval(mod, ex)
                    end
                end
            catch err
                return (ok=false, page=rel_page, line=b.startline,
                        err=sprint(showerror, err), slow=slow_blocks,
                        n_blocks=length(results))
            end
            dt = time() - t0
            dt > BC_BLOCK_CAP_SEC && push!(slow_blocks, (rel_page, b.startline, dt))
            continue
        end

        grp_key = isempty(b.group) ? "__anon_$(anon_idx += 1)" : b.group
        sandbox = get!(sandboxes, grp_key) do
            Module(gensym("atexample_" * replace(grp_key, r"[^A-Za-z0-9_]" => "_")))
        end
        sym = nameof(sandbox)

        t0 = time()
        if b.kind === :setup
            try
                cd(workdir) do
                    include_string(sandbox, b.code, "$(rel_page):$(b.startline)")
                end
            catch err
                return (ok=false, page=rel_page, line=b.startline,
                        err=sprint(showerror, err), slow=slow_blocks, n_blocks=length(results))
            end
            dt = time() - t0
            dt > BC_BLOCK_CAP_SEC && push!(slow_blocks, (rel_page, b.startline, dt))
        elseif b.kind === :example
            result = nothing
            buffer = IOBuffer()
            captured_io = IOBuffer()
            code_to_run = b.code
            if b.continued
                continued_buf[sym] = get(continued_buf, sym, "") * "\n" * b.code
            else
                code_to_run = if haskey(continued_buf, sym)
                    cprev = pop!(continued_buf, sym)
                    cprev * "\n" * b.code
                else
                    b.code
                end
                try
                    exprs = _bc_parse_toplevel_exprs(code_to_run, "$(rel_page):$(b.startline)")
                    for ex in exprs
                        c = IOCapture.capture(; rethrow=InterruptException, color=false) do
                            cd(workdir) do
                                Core.eval(sandbox, ex)
                            end
                        end
                        Core.eval(sandbox, Expr(:global, Expr(:(=), :ans, QuoteNode(c.value))))
                        result = c.value
                        print(buffer, c.output)
                        print(captured_io, c.output)
                        if c.error
                            return (ok=false, page=rel_page, line=b.startline,
                                    err=sprint(showerror, c.value), slow=slow_blocks,
                                    n_blocks=length(results))
                        end
                    end
                catch err
                    return (ok=false, page=rel_page, line=b.startline,
                            err=sprint(showerror, err), slow=slow_blocks,
                            n_blocks=length(results))
                end
            end
            dt = time() - t0
            dt > BC_BLOCK_CAP_SEC && push!(slow_blocks, (rel_page, b.startline, dt))
            input_code = _bc_droplines(b.code)
            outputs = try
                _bc_extract_outputs(result, buffer, sandbox)
            catch err
                return (ok=false, page=rel_page, line=b.startline,
                        err=sprint(showerror, err), slow=slow_blocks,
                        n_blocks=length(results))
            end
            if !b.continued && !occursin(r"#\s*lint:\s*allow-warn\b", code_to_run)
                cap_str = String(take!(captured_io))
                plain_str = get(outputs, "__stdout__", "") * "\n" * get(outputs, "text/plain", "")
                for s_chk in (cap_str, plain_str)
                    if occursin(_BC_WARN_RE, s_chk)
                        m_w = match(r"(?:^|\n)\s*((?:┌\s*Warning:|Warning:)[^\n]*)", s_chk)
                        w_msg = m_w === nothing ? "Warning detected" : strip(m_w.captures[1])
                        return (ok=false, page=rel_page, line=b.startline,
                                err="[EXAMPLE_WARN] @example block emitted warning (R8): $(w_msg)",
                                slow=slow_blocks, n_blocks=length(results))
                    end
                    if occursin(_BC_UNCONVERGED_RE, s_chk)
                        return (ok=false, page=rel_page, line=b.startline,
                                err="[EXAMPLE_WARN] @example block rendered unconverged estimator (`Converged  No`, R8)",
                                slow=slow_blocks, n_blocks=length(results))
                    end
                end
            end
            push!(results, CachedExampleOutput(b.code, input_code, outputs, dt))
        end
    end

    mkpath(dirname(cache_path))
    tmp = cache_path * ".tmp.$(getpid())"
    JLD2.jldsave(tmp;
        cache_version=BC_CACHE_VER,
        rel_page=rel_page,
        raw_codes=[r.raw_code for r in results],
        input_codes=[r.input_code for r in results],
        outputs=[r.outputs for r in results],
        elapseds=[r.elapsed for r in results],
    )
    mv(tmp, cache_path; force=true)
    return (ok=true, page=rel_page, line=0, err="", slow=slow_blocks, n_blocks=length(results))
end

# -----------------------------------------------------------------------------
# 4. Parallel Cache Warmer
# -----------------------------------------------------------------------------

const _BC_ACTIVE_CACHE = Dict{String,Vector{CachedExampleOutput}}()
const _BC_PAGE_CURSORS = Dict{String,Int}()

function _load_cached_page(cache_path::String)::Vector{CachedExampleOutput}
    JLD2.jldopen(cache_path, "r") do f
        rc = f["raw_codes"]::Vector{String}
        ic = f["input_codes"]::Vector{String}
        oo = f["outputs"]::Vector{Dict{String,String}}
        el = f["elapseds"]::Vector{Float64}
        return [CachedExampleOutput(rc[i], ic[i], oo[i], el[i]) for i in eachindex(rc)]
    end
end

const _BC_HEAVY_PAGES = Set{String}([
    "statistical_identification.md", "nonlinear_ts.md", "svar_identification.md",
    "discrete_ldv.md", "structural_estimation.md", "solvers_global.md",
    "heterogeneous_agents.md", "rational_inattention.md", "policy_counterfactuals.md",
    "factor_favar.md", "volatility.md",
])

# All v2 manual pages run compact setups optimized for -O0 fast-JIT workers.
const _BC_LOOP_PAGES = Set{String}()

function warm_doc_cache!(;
    pages::Union{Nothing,Vector{String}}=nothing,
    n_workers::Int=parse(Int, get(ENV, "DOCS_WORKERS", get(ENV, "CI", "false") == "true" ? "2" : "1")),
    force::Bool=false,
    verify_eval::Bool=false,
    strict_time::Bool=false,
)
    t0 = time()
    mkpath(BC_CACHE_DIR)
    src_hash = compute_src_tree_hash()
    all_pages = pages === nothing ? collect_doc_pages() : pages

    jobs = Tuple{String,String,String}[]      # (mdfile, cache_path, rel_page)
    page_keys = Dict{String,String}()         # rel_page => cache_path
    n_exec_pages = 0

    for mdfile in all_pages
        rel = relpath(mdfile, BC_SRC_DOCS)
        blocks = parse_exec_blocks(mdfile)
        has_se = any(b -> b.kind === :setup || b.kind === :example, blocks)
        has_ev = verify_eval && any(b -> b.kind === :eval, blocks)
        (has_se || has_ev) || continue
        n_exec_pages += 1
        key = page_cache_key(src_hash, blocks)
        cpath = joinpath(BC_CACHE_DIR, key * ".jld2")
        page_keys[rel] = cpath
        if force || !isfile(cpath)
            push!(jobs, (mdfile, cpath, rel))
        end
    end

    n_hit = n_exec_pages - length(jobs)
    @info "build_cache: $(n_exec_pages) executable pages ($(n_hit) cache hit, $(length(jobs)) to run)"

    slow_all = Tuple{String,Int,Float64}[]
    failures = Tuple{String,Int,String}[]

    if !isempty(jobs)
        # Schedule heavy JIT/MCMC pages first, then largest pages first for greedy load balancing
        sort!(jobs; by=j -> (j[3] in _BC_HEAVY_PAGES ? 0 : 1, -filesize(j[1])))
        nw = min(max(1, n_workers), length(jobs))
        if nw == 1
            if !isdefined(Main, :MacroEconometricModels)
                Core.eval(Main, :(using MacroEconometricModels, DataFrames, Distributions, Random, LinearAlgebra, Statistics))
            end
            n_jobs = length(jobs)
            for (jidx, (mdfile, cpath, rel)) in enumerate(jobs)
                res = evaluate_page_to_cache(mdfile, cpath, rel; verify_eval=verify_eval)
                append!(slow_all, res.slow)
                if !res.ok
                    @warn "build_cache [$(jidx)/$(n_jobs)] FAIL $(rel):$(res.line)"
                    push!(failures, (res.page, res.line, res.err))
                elseif jidx % 10 == 0 || jidx == n_jobs
                    @info "build_cache [$(jidx)/$(n_jobs)] OK ($(rel))"
                end
                GC.gc(false)
            end
        else
            loop_jobs = filter(j -> j[3] in _BC_LOOP_PAGES, jobs)
            o0_jobs   = filter(j -> !(j[3] in _BC_LOOP_PAGES), jobs)
            if !isempty(loop_jobs) && !isempty(o0_jobs)
                n_loop = min(max(1, nw >= 5 ? 2 : 1), length(loop_jobs))
                n_o0   = min(max(1, nw - n_loop), length(o0_jobs))
            elseif !isempty(loop_jobs)
                n_loop = min(nw, length(loop_jobs))
                n_o0   = 0
            else
                n_loop = 0
                n_o0   = min(nw, length(o0_jobs))
            end

            loop_wids = n_loop > 0 ? addprocs(
                n_loop;
                exeflags=["--project=$(BC_DOCS_DIR)", "--startup-file=no", "--threads=1", "-O2"],
                env=["OPENBLAS_NUM_THREADS" => "1"],
            ) : Int[]
            o0_wids = n_o0 > 0 ? addprocs(
                n_o0;
                exeflags=["--project=$(BC_DOCS_DIR)", "--startup-file=no", "--threads=1", "-O0"],
                env=["OPENBLAS_NUM_THREADS" => "1"],
            ) : Int[]
            all_wids = vcat(loop_wids, o0_wids)

            try
                bc_path = joinpath(BC_DOCS_DIR, "build_cache.jl")
                Distributed.remotecall_eval(Main, all_wids, quote
                    using MacroEconometricModels
                    using DataFrames
                    using Distributions
                    using Random
                    using LinearAlgebra
                    using Statistics
                    include($bc_path)
                end)
                loop_res = Any[]
                o0_res = Any[]
                @sync begin
                    if !isempty(loop_jobs)
                        @async begin
                            loop_res = pmap(WorkerPool(loop_wids), loop_jobs) do (mdfile, cpath, rel)
                                try
                                    evaluate_page_to_cache(mdfile, cpath, rel; verify_eval=verify_eval)
                                catch err
                                    (ok=false, page=rel, line=0, err=sprint(showerror, err),
                                     slow=Tuple{String,Int,Float64}[], n_blocks=0)
                                end
                            end
                        end
                    end
                    if !isempty(o0_jobs)
                        @async begin
                            o0_res = pmap(WorkerPool(o0_wids), o0_jobs) do (mdfile, cpath, rel)
                                try
                                    evaluate_page_to_cache(mdfile, cpath, rel; verify_eval=verify_eval)
                                catch err
                                    (ok=false, page=rel, line=0, err=sprint(showerror, err),
                                     slow=Tuple{String,Int,Float64}[], n_blocks=0)
                                end
                            end
                        end
                    end
                end
                for res in Iterators.flatten((loop_res, o0_res))
                    append!(slow_all, res.slow)
                    if !res.ok
                        push!(failures, (res.page, res.line, res.err))
                    end
                end
            finally
                rmprocs(all_wids)
            end
        end
    end

    if !isempty(slow_all)
        sort!(slow_all; by=x -> x[3], rev=true)
        @warn "build_cache: $(length(slow_all)) block(s) exceeded $(BC_BLOCK_CAP_SEC)s cap (top 10 shown)" top_slow=first(slow_all, min(10, length(slow_all)))
        if strict_time
            error("build_cache: --strict-time failed — $(length(slow_all)) block(s) exceeded $(BC_BLOCK_CAP_SEC)s")
        end
    end

    # Load all cached pages into memory for O(1) Documenter ExpanderPipeline lookup
    # and validate cached outputs against [EXAMPLE_WARN] so no stale cached warnings slip through.
    empty!(_BC_ACTIVE_CACHE)
    empty!(_BC_PAGE_CURSORS)
    for (rel, cpath) in page_keys
        isfile(cpath) || continue
        entries = _load_cached_page(cpath)
        for (bidx, ent) in enumerate(entries)
            occursin(r"#\s*lint:\s*allow-warn\b", ent.raw_code) && continue
            plain_str = get(ent.outputs, "__stdout__", "") * "\n" * get(ent.outputs, "text/plain", "")
            if occursin(_BC_WARN_RE, plain_str)
                m_w = match(r"(?:^|\n)\s*((?:┌\s*Warning:|Warning:)[^\n]*)", plain_str)
                w_msg = m_w === nothing ? "Warning detected" : strip(m_w.captures[1])
                rm(cpath; force=true)
                push!(failures, (rel, bidx, "[EXAMPLE_WARN] cached @example block (#$(bidx)) emitted warning (R8): $(w_msg)"))
            elseif occursin(_BC_UNCONVERGED_RE, plain_str)
                rm(cpath; force=true)
                push!(failures, (rel, bidx, "[EXAMPLE_WARN] cached @example block (#$(bidx)) rendered unconverged estimator (`Converged  No`, R8)"))
            end
        end
        _BC_ACTIVE_CACHE[normpath(rel)] = entries
    end

    if !isempty(failures)
        for (pg, ln, em) in failures
            @error "build_cache FAILED: docs/src/$(pg):$(ln)\n$(em)"
        end
        error("build_cache: $(length(failures)) page(s) failed execution")
    end

    elapsed = round(time() - t0; digits=2)
    @info "build_cache: ready ($(length(_BC_ACTIVE_CACHE)) pages loaded) in $(elapsed)s"
    return elapsed
end

# -----------------------------------------------------------------------------
# 5. Documenter 1.17 ExpanderPipeline Integration
# -----------------------------------------------------------------------------

const _BC_ENABLED = Ref(false)

abstract type CachedExampleBlocks <: Documenter.Expanders.NestedExpanderPipeline end
abstract type CachedSetupBlocks <: Documenter.Expanders.NestedExpanderPipeline end

function _bc_page_rel(page)::String
    return normpath(relpath(page.source, BC_SRC_DOCS))
end

function _bc_has_cache(page)::Bool
    return _BC_ENABLED[] && haskey(_BC_ACTIVE_CACHE, _bc_page_rel(page))
end

Documenter.Selectors.order(::Type{CachedExampleBlocks}) = 7.9
Documenter.Selectors.order(::Type{CachedSetupBlocks}) = 9.9

Documenter.Selectors.matcher(::Type{CachedExampleBlocks}, node, page, doc) =
    !Documenter.is_draft(doc, page) && Documenter.iscode(node, r"^@example") && _bc_has_cache(page)

Documenter.Selectors.matcher(::Type{CachedSetupBlocks}, node, page, doc) =
    !Documenter.is_draft(doc, page) && Documenter.iscode(node, r"^@setup") && _bc_has_cache(page)

function Documenter.Selectors.runner(::Type{CachedSetupBlocks}, node, page, doc)
    x = node.element
    node.element = Documenter.SetupNode(x.info, x.code)
    return nothing
end

function Documenter.Selectors.runner(::Type{CachedExampleBlocks}, node, page, doc)
    x = node.element
    rel = _bc_page_rel(page)
    entries = _BC_ACTIVE_CACHE[rel]
    idx = get(_BC_PAGE_CURSORS, rel, 0) + 1
    _BC_PAGE_CURSORS[rel] = idx
    if idx > length(entries) || strip(entries[idx].raw_code) != strip(x.code)
        # Safety fallback to standard Documenter execution if block stream ever diverges
        return Documenter.Selectors.runner(Documenter.Expanders.ExampleBlocks, node, page, doc)
    end
    entry = entries[idx]
    content = Documenter.MarkdownAST.Node[]
    if !isempty(entry.input_code)
        push!(content, Documenter.MarkdownAST.Node(Documenter.MarkdownAST.CodeBlock("julia", entry.input_code)))
    end
    if !isempty(entry.outputs)
        stdout_str = get(entry.outputs, "__stdout__", "")
        if !isempty(stdout_str)
            push!(content, Documenter.MarkdownAST.Node(
                Documenter.MultiOutputElement(Dict{MIME,Any}(MIME"text/plain"() => stdout_str))
            ))
        end
        mdict = Dict{MIME,Any}()
        for (k, v) in entry.outputs
            k == "__stdout__" && continue
            mdict[MIME(k)] = v
        end
        if !isempty(mdict)
            push!(content, Documenter.MarkdownAST.Node(Documenter.MultiOutputElement(mdict)))
        end
    end
    node.element = Documenter.MultiOutput(x)
    append!(node.children, content)
    return nothing
end

function install_cached_expanders!()
    _BC_ENABLED[] = true
    return nothing
end

# -----------------------------------------------------------------------------
# 6. CLI Entrypoint
# -----------------------------------------------------------------------------

function _bc_main(args::Vector{String})
    if "--clean" in args
        rm(BC_CACHE_DIR; recursive=true, force=true)
        println("Removed $(BC_CACHE_DIR)")
        return
    end
    if "--sync-bib" in args
        n = sync_references_bib!()
        println("Synced $(n) entries to docs/src/references.bib")
        return
    end
    verify_mode = "--verify" in args
    strict_time = "--strict-time" in args
    force = verify_mode || ("--force" in args)
    file_args = filter(a -> !startswith(a, "--"), args)
    pages = isempty(file_args) ? nothing : [abspath(a) for a in file_args]
    sync_references_bib!()
    warm_doc_cache!(; pages=pages, force=force, verify_eval=verify_mode, strict_time=strict_time)
end

if abspath(PROGRAM_FILE) == @__FILE__
    _bc_main(ARGS)
end

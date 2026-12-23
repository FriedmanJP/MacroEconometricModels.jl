#!/usr/bin/env julia
# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# MacroEconometricModels.jl — Documentation Test Suite v2 (Tiers 1–4)
#
# Package-load-free E2E test suite for Tiers 1–3 (< 3s) enforcing docs/docrule.md
# v2 (R1–R16) and docs/lint_docs.jl v2, plus Tier 4 full execution & build checks.
#
# Usage:
#   julia --project=docs docs/test/test_docrule_suite.jl           # Tiers 1–3
#   julia --project=docs docs/test/test_docrule_suite.jl --tier 1  # Tier 1 only
#   julia --project=docs docs/test/test_docrule_suite.jl --tier 2  # Tier 2 only
#   julia --project=docs docs/test/test_docrule_suite.jl --tier 3  # Tier 3 only
#   julia --project=docs docs/test/test_docrule_suite.jl --tier 4  # Tier 4 only
#   julia --project=docs docs/test/test_docrule_suite.jl --all     # Tiers 1–4
#   julia --project=docs docs/test/test_docrule_suite.jl --audit   # Audit report

using Test

const SUITE_DOCS_DIR = normpath(joinpath(@__DIR__, ".."))
const MAKE_JL = joinpath(SUITE_DOCS_DIR, "make.jl")
const LINT_JL = joinpath(SUITE_DOCS_DIR, "lint_docs.jl")
const BANNER = "="^80

include(LINT_JL)

const ANCHOR_REGEX = Regex(
    "^#\\s+.*(?:\\(@id\\s+([A-Za-z0-9_\\-\\.]+)\\)|" *
    "\\[.*\\]\\(@id\\s+([A-Za-z0-9_\\-\\.]+)\\))",
)

# -----------------------------------------------------------------------------
# make.jl AST helpers
# -----------------------------------------------------------------------------

function extract_pages_ast(make_file::String)
    content = read(make_file, String)
    ast = Meta.parseall(content; filename=make_file)
    function find_pages(ex)
        ex isa Expr || return nothing
        if (ex.head === :kw || ex.head === :(=)) && ex.args[1] === :pages
            return ex.args[2]
        end
        for a in ex.args
            res = find_pages(a)
            res !== nothing && return res
        end
        return nothing
    end
    pages_ex = find_pages(ast)
    pages_ex === nothing && error("Could not locate `pages` in $(make_file)")
    return Core.eval(Module(), pages_ex)
end

function extract_registered_files(pages_tree)
    files = String[]
    function traverse(item)
        if item isa Pair
            _, v = item
            if v isa String
                endswith(v, ".md") && push!(files, v)
            elseif v isa Vector
                for sub in v
                    traverse(sub)
                end
            end
        elseif item isa Vector
            for sub in item
                traverse(sub)
            end
        end
        return nothing
    end
    traverse(pages_tree)
    return sort(unique(files))
end

# -----------------------------------------------------------------------------
# Tier 1: Structural Invariants & Registry Parity
# -----------------------------------------------------------------------------

function run_tier1_tests(audit_mode::Bool=false)
    @testset "Tier 1: Structural Invariants & Registry Parity" begin
        disk_pages = collect_pages()
        pages_tree = extract_pages_ast(MAKE_JL)
        make_pages = extract_registered_files(pages_tree)

        @testset "1.1 File Registry Parity (make.jl ↔ docs/src)" begin
            missing_on_disk = setdiff(make_pages, disk_pages)
            omitted_from_make = setdiff(disk_pages, make_pages)
            !isempty(missing_on_disk) && println("  [T1.1] In make.jl, missing on disk: ", missing_on_disk)
            !isempty(omitted_from_make) && println("  [T1.1] On disk, omitted from make.jl: ", omitted_from_make)
            @test isempty(missing_on_disk)
            @test isempty(omitted_from_make)
            @test length(disk_pages) == length(make_pages)
        end

        @testset "1.2 Single H1 & (@id ...) Anchor Integrity (R2)" begin
            h1_re = r"^#\s+(.+)$"
            anchor_re = r"\(@id\s+([A-Za-z0-9_\-\.]+)\)"
            missing_h1 = String[]
            multiple_h1 = Tuple{String,Vector{Int}}[]
            missing_anchor = Tuple{String,Int,String}[]

            for rel in disk_pages
                lines = readlines(joinpath(SRCDOCS, rel))
                fenced = fenced_line_set(parse_code_blocks(lines))
                h1_lines = [idx for (idx, line) in enumerate(lines)
                            if !(idx in fenced) && occursin(h1_re, line)]
                if isempty(h1_lines)
                    push!(missing_h1, rel)
                elseif length(h1_lines) > 1
                    push!(multiple_h1, (rel, h1_lines))
                elseif match(anchor_re, lines[h1_lines[1]]) === nothing
                    push!(missing_anchor, (rel, h1_lines[1], lines[h1_lines[1]]))
                end
            end

            @test isempty(missing_h1)
            @test isempty(multiple_h1)
            @test isempty(missing_anchor)
        end

        @testset "1.3 Heading Depth (0 H4+ Headings on Narrative Pages, R2)" begin
            h4_violations = Tuple{String,Int,String}[]
            for rel in disk_pages
                page_type(rel) === :reference && continue
                lines = readlines(joinpath(SRCDOCS, rel))
                fenced = fenced_line_set(parse_code_blocks(lines))
                for (idx, line) in enumerate(lines)
                    idx in fenced && continue
                    occursin(r"^####+\s+\S", line) && push!(h4_violations, (rel, idx, line))
                end
            end
            @test isempty(h4_violations)
        end

        @testset "1.4 HTML Directive Safety & Plot Asset Existence (R10)" begin
            bare_raw_html = Tuple{String,Int,String}[]
            missing_assets = Tuple{String,Int,String}[]

            for rel in disk_pages
                lines = readlines(joinpath(SRCDOCS, rel))
                blocks = parse_code_blocks(lines)
                fenced = fenced_line_set(blocks)
                for (idx, line) in enumerate(lines)
                    trimmed = strip(line)
                    if !(idx in fenced) && occursin(r"^@raw\s+html\b", trimmed)
                        push!(bare_raw_html, (rel, idx, line))
                    end
                    for rx in (r"src=\"([^\"]*assets/plots/[^\"]+)\"",
                               r"!\[[^\]]*\]\(([^)]*assets/plots/[^)]+)\)")
                        for m in eachmatch(rx, line)
                            base = replace(m.captures[1], r".*assets/plots/" => "")
                            if !isfile(joinpath(SRCDOCS, "assets", "plots", base))
                                push!(missing_assets, (rel, idx, base))
                            end
                        end
                    end
                end
            end

            @test isempty(bare_raw_html)
            @test isempty(missing_assets)
        end

        @testset "1.5 Terminal References on Method & Grammar Pages (R4)" begin
            missing_refs = String[]
            non_terminal_refs = Tuple{String,Int,String}[]

            for rel in disk_pages
                pt = page_type(rel)
                pt in (:method, :grammar) || continue
                lines = readlines(joinpath(SRCDOCS, rel))
                fenced = fenced_line_set(parse_code_blocks(lines))
                ref_idx = 0
                for (idx, line) in enumerate(lines)
                    idx in fenced && continue
                    if occursin(r"^##\s+References\s*$", line)
                        ref_idx = idx
                    elseif ref_idx > 0 && occursin(r"^##\s+\S", line)
                        push!(non_terminal_refs, (rel, idx, line))
                    end
                end
                ref_idx == 0 && push!(missing_refs, rel)
            end

            @test isempty(missing_refs)
            @test isempty(non_terminal_refs)
        end

        @testset "1.6 Theme Assets: C1 CSS, WCAG AA/AAA, Zero !important & DOM Parity" begin
            V_live = Violation[]
            check_theme_assets!(V_live)
            if !isempty(V_live)
                for v in V_live
                    println("  [T1.6] $(v.file):$(v.line) [$(v.rule)] $(v.msg)")
                end
            end
            @test isempty(V_live)

            css_orig = read(joinpath(SRCDOCS, "assets", "custom.css"), String)
            js_path  = joinpath(SRCDOCS, "assets", "theme-toggle.js")
            mktempdir() do tmpd
                # Negative 1: !important rejected
                p1 = joinpath(tmpd, "imp.css")
                write(p1, css_orig * "\n#documenter a { color: #1B4965 !important; }\n")
                V1 = Violation[]
                check_theme_assets!(V1; css_path=p1, js_path=js_path, build_dir=joinpath(tmpd, "nobuild"))
                @test any(v -> v.rule == "CSS_IMPORTANT", V1)

                # Negative 2: hidden .documenter-example-output rejected
                p2 = joinpath(tmpd, "hide.css")
                write(p2, replace(css_orig, "display: block;" => "display: none;"; count=1))
                V2 = Violation[]
                check_theme_assets!(V2; css_path=p2, js_path=js_path, build_dir=joinpath(tmpd, "nobuild"))
                @test any(v -> v.rule == "CSS_VISIBLE_OUTPUT", V2)

                # Negative 3: WCAG contrast failure rejected
                p3 = joinpath(tmpd, "wcag.css")
                write(p3, replace(css_orig, "--c1-muted: #525860;" => "--c1-muted: #999999;"; count=1))
                V3 = Violation[]
                check_theme_assets!(V3; css_path=p3, js_path=js_path, build_dir=joinpath(tmpd, "nobuild"))
                @test any(v -> v.rule == "CSS_WCAG", V3)

                # Negative 4: dead selector / unknown class rejected
                p4 = joinpath(tmpd, "dead.css")
                write(p4, css_orig * "\n.search-modal, .unknown-dead-class { color: var(--c1-ink); }\n")
                V4 = Violation[]
                check_theme_assets!(V4; css_path=p4, js_path=js_path, build_dir=joinpath(tmpd, "nobuild"))
                @test count(v -> v.rule == "CSS_SELECTOR", V4) >= 2
            end
        end

        @testset "1.7 Single-Theme Decomposition & Zero Ampersand Bundling (R1–R2)" begin
            @test page_type("index.md") === :landing
            @test page_type("getting_started/installation.md") === :guide
            @test page_type("getting_started/migration_v2.md") === :guide
            @test page_type("structural/dsl_overview.md") === :grammar
            @test page_type("structural/extending_blocks.md") === :guide
            @test page_type("notation.md") === :guide
            @test page_type("bibliography.md") === :guide
            @test page_type("api.md") === :reference
            @test page_type("api/structural.md") === :reference
            @test page_type("multivariate/var.md") === :method
            @test page_type("timeseries/midas.md") === :method
            @test METHOD_SKELETON == [
                "Syntax", "Quick Start", "Model Specification", "Empirical Usage",
                "Options", "Stored Results", "Methodology", "References",
            ]
            @test GRAMMAR_SKELETON == [
                "Syntax", "Declarations", "Compilation Pipeline",
                "Diagnostics", "Worked Example", "References",
            ]

            V_make = Violation[]
            check_make_pages_ampersand!(V_make; make_path=MAKE_JL)
            @test isempty(V_make)

            amp_headings = Tuple{String,Int,String}[]
            for rel in disk_pages
                lines = readlines(joinpath(SRCDOCS, rel))
                fenced = fenced_line_set(parse_code_blocks(lines))
                for (idx, line) in enumerate(lines)
                    idx in fenced && continue
                    if occursin(r"^#{1,3}(?!#)\s+", line)
                        htxt = replace(line, r"^#{1,3}\s+" => "", r"\s*\(@id\s+[^)]+\)\s*$" => "")
                        occursin('&', htxt) && push!(amp_headings, (rel, idx, line))
                    end
                end
            end
            @test isempty(amp_headings)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# Tier 2: Mechanical Linter, Math & Code Block Rigor
# -----------------------------------------------------------------------------

function run_tier2_tests(audit_mode::Bool=false)
    @testset "Tier 2: Mechanical Linter, Math & Code Block Rigor" begin
        disk_pages = collect_pages()

        @testset "2.1 lint_docs.jl v2 Mechanical Gate (R1–R16)" begin
            cmd = `$(Base.julia_cmd()) --project=$(SUITE_DOCS_DIR) $(LINT_JL)`
            proc = run(pipeline(cmd; stdout=stdout, stderr=stderr); wait=true)
            @test proc.exitcode == 0
        end

        @testset "2.2 Display Math & Placeholder Hygiene (R8–R9)" begin
            placeholders = Tuple{String,Int,String}[]
            missing_where_v2 = Tuple{String,Int}[]
            total_math = 0

            for rel in disk_pages
                pt = page_type(rel)
                lines = readlines(joinpath(SRCDOCS, rel))
                blocks = parse_code_blocks(lines)
                n = length(lines)
                for b in blocks
                    for (ln, l) in b.lines
                        if occursin(r"\b(?:TODO|FIXME|XXX)\b", l) || occursin(r"^\s*\.\.\.\s*$", l)
                            push!(placeholders, (rel, ln, l))
                        end
                    end
                    if b.kind === :math && pt in (:method, :grammar)
                        total_math += 1
                        if !(rel in _PENDING_NARRATIVE_REWRITE_PAGES)
                            j = b.endline + 1
                            while j <= n && isempty(strip(lines[j]))
                                j += 1
                            end
                            if j <= n && strip(lines[j]) != "```math"
                                if !occursin(r"^(?:where:?|\*\*where\*\*:?|\*where\*:?|Where:?)\b", strip(lines[j]))
                                    push!(missing_where_v2, (rel, b.startline))
                                end
                            elseif j > n
                                push!(missing_where_v2, (rel, b.startline))
                            end
                        end
                    end
                end
            end

            @test total_math > 0
            @test isempty(placeholders)
            @test isempty(missing_where_v2)
        end

        @testset "2.3 First-Block Preparation, Named Sandbox & Output Hygiene (R8)" begin
            multigroups = Tuple{String,Vector{String}}[]
            setup_blocks = Tuple{String,Int}[]
            unnamed_examples = Tuple{String,Int}[]
            missing_first_import = Tuple{String,Int}[]
            dup_using_mem = Tuple{String,Int}[]
            hidden_code = Tuple{String,Int,String}[]
            verbose_pairs = Tuple{String,Int,String}[]
            println_in_example = Tuple{String,Int,String}[]
            report_in_static_v2 = Tuple{String,Int,String}[]

            for rel in disk_pages
                is_ref = page_type(rel) === :reference
                lines = readlines(joinpath(SRCDOCS, rel))
                blocks = parse_code_blocks(lines)
                groups = String[]
                ex_blocks = CodeBlock[]
                for b in blocks
                    if b.kind === :setup || b.kind === :example
                        push!(groups, isempty(b.name) ? "<anon>" : b.name)
                    end
                    if !is_ref && b.kind === :setup
                        push!(setup_blocks, (rel, b.startline))
                    elseif b.kind === :example
                        push!(ex_blocks, b)
                        !is_ref && isempty(b.name) && push!(unnamed_examples, (rel, b.startline))
                        for (ln, l) in b.lines
                            if !is_ref && occursin(r"#\s*hide\s*$", l) && !startswith(strip(l), "#")
                                push!(hidden_code, (rel, ln, l))
                            end
                            if !is_ref && occursin(r"\bPair\{|\bPair\[", l) && !occursin(r"#\s*lint:\s*ignore\b", l)
                                push!(verbose_pairs, (rel, ln, l))
                            end
                            if occursin(r"\bprintln\s*\(", l) && !occursin(r"#\s*lint:\s*ignore", l)
                                push!(println_in_example, (rel, ln, l))
                            end
                        end
                    elseif b.kind === :julia && !is_ref
                        for (ln, l) in b.lines
                            if !(rel in _PENDING_NARRATIVE_REWRITE_PAGES) &&
                               occursin(r"\breport\s*\(", l) && !occursin(r"#\s*lint:\s*ignore", l)
                                push!(report_in_static_v2, (rel, ln, l))
                            end
                            if occursin(r"\bPair\{|\bPair\[", l) && !occursin(r"#\s*lint:\s*ignore\b", l)
                                push!(verbose_pairs, (rel, ln, l))
                            end
                        end
                    end
                end
                if !is_ref && !isempty(ex_blocks)
                    !_has_package_import(ex_blocks[1]; require_mem=true) &&
                        push!(missing_first_import, (rel, ex_blocks[1].startline))
                    for bk in ex_blocks[2:end]
                        has_dup, dup_ln = _has_redundant_using_mem(bk)
                        has_dup && push!(dup_using_mem, (rel, dup_ln))
                    end
                end
                ug = unique(groups)
                length(ug) > 1 && push!(multigroups, (rel, ug))
            end

            @test isempty(multigroups)
            @test isempty(setup_blocks)
            @test isempty(unnamed_examples)
            @test isempty(missing_first_import)
            @test isempty(dup_using_mem)
            @test isempty(hidden_code)
            @test isempty(verbose_pairs)
            @test isempty(println_in_example)
            @test isempty(report_in_static_v2)

            # Negative & boundary unit tests for [AMPERSAND_BAN], [NO_TUPLE_DUMP],
            # [EXAMPLE_WARN], [NO_SETUP_BLOCK], [FIRST_BLOCK_PREP], [VERBOSE_PAIR], and R3 caps
            mktempdir() do tmpd
                bad_make = joinpath(tmpd, "make.jl")
                write(bad_make, "makedocs(pages = [\"VAR & BVAR\" => \"multivariate/var.md\"])\n")
                Vm = Violation[]
                check_make_pages_ampersand!(Vm; make_path=bad_make)
                @test any(v -> v.rule == "AMPERSAND_BAN", Vm)

                bad_lines = [
                    "# [Linear & IV](@id bad_slug)",
                    "```@example grp",
                    "with_log_level(:error) do; 1 + 1; end",
                    "(a = 1.0, b = 2.0)",
                    "```",
                ]
                bad_blocks = parse_code_blocks(bad_lines)
                Vb = Violation[]
                check_markdown_baseline!(Vb, "regression/bad_slug.md", bad_lines, bad_blocks,
                                         Dict{String,Set{String}}(), false)
                @test any(v -> v.rule == "AMPERSAND_BAN", Vb)
                @test count(v -> v.rule == "NO_TUPLE_DUMP", Vb) >= 2

                # [NO_SETUP_BLOCK], [FIRST_BLOCK_PREP], [VERBOSE_PAIR]
                fb_bad_lines = [
                    "# Sample (@id sample)",
                    "```@setup s1",
                    "using MacroEconometricModels",
                    "```",
                    "```@example grp",
                    "# using MacroEconometricModels",
                    "s = \"using MacroEconometricModels\"",
                    "using Random",
                    "x = 1 # hide",
                    "meta = Pair{Symbol,Any}[:a => 1]",
                    "```",
                    "```@example",
                    "using MacroEconometricModels",
                    "```",
                    "```julia",
                    "p = Pair[:k => 1]",
                    "p_ok = Pair[:k => 1] # lint: ignore",
                    "```",
                    "| Field | Type |",
                    "|---|---|",
                    "| `files` | `Vector{Pair{String,String}}` |",
                ]
                Vfb = Violation[]
                check_markdown_v2_strict!(Vfb, "multivariate/sample.md", fb_bad_lines,
                                          parse_code_blocks(fb_bad_lines))
                @test count(v -> v.rule == "NO_SETUP_BLOCK", Vfb) == 1
                # (1) first block lacks MacroEconometricModels import, (2) # hide on code line,
                # (3) unnamed @example, (4) subsequent block repeats using MacroEconometricModels
                @test count(v -> v.rule == "FIRST_BLOCK_PREP", Vfb) == 4
                @test count(v -> v.rule == "VERBOSE_PAIR", Vfb) == 2

                fb_ok_lines = [
                    "# Sample (@id sample)",
                    "```@example grp",
                    "# comment # hide",
                    "using MacroEconometricModels, Random",
                    "opts = [:k => 1]",
                    "```",
                    "```@example grp",
                    "import MacroEconometricModels: report",
                    "opts2 = [:m => 2]",
                    "```",
                ]
                Vok = Violation[]
                check_markdown_v2_strict!(Vok, "multivariate/sample.md", fb_ok_lines,
                                          parse_code_blocks(fb_ok_lines))
                @test !any(v -> v.rule in ("NO_SETUP_BLOCK", "FIRST_BLOCK_PREP", "VERBOSE_PAIR"), Vok)

                # Reference pages skip narrative setup/first-block/Pair gates
                Vref = Violation[]
                check_markdown_v2_strict!(Vref, "api/core.md", fb_bad_lines,
                                          parse_code_blocks(fb_bad_lines))
                @test isempty(Vref)

                # [PLOT_CALL] prefix parity & non-trailing PlotOutput guard (R10)
                pc_bad_lines = [
                    "# Sample (@id sample)",
                    "```@example grp",
                    "using MacroEconometricModels",
                    "report(m)",
                    "```",
                    "![IRF](../assets/plots/irf_freq.svg)",
                    "![IRF dark](../assets/plots/irf_freq_dark.svg)",
                    "```@example grp",
                    "fig = plot_result(m)",
                    "```",
                    "![FEVD](../assets/plots/fevd_freq.svg)",
                    "![FEVD dark](../assets/plots/fevd_freq_dark.svg)",
                ]
                Vpc_bad = Violation[]
                check_markdown_v2_strict!(Vpc_bad, "multivariate/sample.md", pc_bad_lines,
                                          parse_code_blocks(pc_bad_lines))
                # (1) irf_freq.svg has 0 plot_result calls before it,
                # (2) block 2 trails on plot_result(m),
                # (3) fevd_freq.svg has only 1 plot_result call before figure #2
                @test count(v -> v.rule == "PLOT_CALL", Vpc_bad) == 3

                pc_ok_lines = [
                    "# Sample (@id sample)",
                    "```@example grp",
                    "using MacroEconometricModels",
                    "fig1 = plot_result(m)",
                    "report(m)",
                    "```",
                    "![IRF](../assets/plots/irf_freq.svg)",
                    "![IRF dark](../assets/plots/irf_freq_dark.svg)",
                    "```@example grp",
                    "fig2 = plot_result(fv)",
                    "report(fv)",
                    "```",
                    "![FEVD](../assets/plots/fevd_freq.svg)",
                    "![FEVD dark](../assets/plots/fevd_freq_dark.svg)",
                ]
                Vpc_ok = Violation[]
                check_markdown_v2_strict!(Vpc_ok, "multivariate/sample.md", pc_ok_lines,
                                          parse_code_blocks(pc_ok_lines))
                @test !any(v -> v.rule == "PLOT_CALL", Vpc_ok)

                # R3 ceilings: Landing 600, Method 2400, Guide/Grammar 2800, prose 450, @example 220
                function _check_r3(rel::String, ls::Vector{String})
                    V_r3 = Violation[]
                    check_markdown_v2_strict!(V_r3, rel, ls, parse_code_blocks(ls))
                    return V_r3
                end
                @test !any(v -> v.rule == "LINE_CAP", _check_r3("index.md", fill("", 600)))
                @test any(v -> v.rule == "LINE_CAP", _check_r3("index.md", fill("", 601)))
                @test !any(v -> v.rule == "LINE_CAP", _check_r3("multivariate/var.md", fill("", 2400)))
                @test any(v -> v.rule == "LINE_CAP", _check_r3("multivariate/var.md", fill("", 2401)))
                @test !any(v -> v.rule == "LINE_CAP", _check_r3("notation.md", fill("", 2800)))
                @test any(v -> v.rule == "LINE_CAP", _check_r3("notation.md", fill("", 2801)))
                @test !any(v -> v.rule == "LINE_CAP", _check_r3("structural/dsl_overview.md", fill("", 2800)))
                @test any(v -> v.rule == "LINE_CAP", _check_r3("structural/dsl_overview.md", fill("", 2801)))
                @test !any(v -> v.rule == "PROSE_BUDGET", _check_r3("notation.md", fill("Prose line.", 450)))
                @test any(v -> v.rule == "PROSE_BUDGET", _check_r3("notation.md", fill("Prose line.", 451)))
                ex220 = vcat(["```@example grp", "using MacroEconometricModels"], fill("x = 1", 219), ["```"])
                ex221 = vcat(["```@example grp", "using MacroEconometricModels"], fill("x = 1", 220), ["```"])
                @test !any(v -> v.rule == "EXAMPLE_BLOCK_CAP", _check_r3("multivariate/var.md", ex220))
                @test any(v -> v.rule == "EXAMPLE_BLOCK_CAP", _check_r3("multivariate/var.md", ex221))

                bad_html_dir = joinpath(tmpd, "build")
                mkpath(bad_html_dir)
                write(joinpath(bad_html_dir, "bad.html"),
                      "<pre class=\"documenter-example-output\">┌ Warning: Matrix singular\n</pre>")
                Vh = Violation[]
                check_built_example_outputs!(Vh; build_dir=bad_html_dir)
                @test any(v -> v.rule == "EXAMPLE_WARN", Vh)
            end
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# Tier 3: Zero-Leak @autodocs & AST API Docstring Integrity
# -----------------------------------------------------------------------------

function run_tier3_tests(audit_mode::Bool=false)
    @testset "Tier 3: Zero-Leak @autodocs & AST API Docstring Integrity" begin
        disk_pages = collect_pages()

        @testset "3.1 100% Private = false on @autodocs Blocks (R15)" begin
            total_autodocs = 0
            missing_private_false = Tuple{String,Int}[]
            for rel in disk_pages
                blocks = parse_code_blocks(readlines(joinpath(SRCDOCS, rel)))
                for b in blocks
                    b.kind === :autodocs || continue
                    total_autodocs += 1
                    has_pf = any(p -> occursin(r"^\s*Private\s*=\s*false\b", p[2]), b.lines)
                    !has_pf && push!(missing_private_false, (rel, b.startline))
                end
            end
            @test total_autodocs > 0
            @test isempty(missing_private_false)
        end

        @testset "3.2 Narrative @docs Ban & Zero Duplicate @docs in api/ (R15)" begin
            narrative_docs = Tuple{String,Int}[]
            api_entries = Dict{String,Vector{Tuple{String,Int}}}()
            intra_dups = Tuple{String,Int,String}[]

            for rel in disk_pages
                blocks = parse_code_blocks(readlines(joinpath(SRCDOCS, rel)))
                is_ref = page_type(rel) === :reference
                for b in blocks
                    b.kind === :docs || continue
                    if !is_ref
                        push!(narrative_docs, (rel, b.startline))
                        continue
                    end
                    startswith(rel, "api/") || continue
                    seen = Set{String}()
                    for (ln, l) in b.lines
                        t = strip(l)
                        isempty(t) && continue
                        sym_clean = replace(t, r"\(\)$" => "")
                        if sym_clean in seen
                            push!(intra_dups, (rel, ln, t))
                        else
                            push!(seen, sym_clean)
                        end
                        push!(get!(api_entries, sym_clean, Tuple{String,Int}[]), (rel, ln))
                    end
                end
            end

            cross_dups = filter(p -> length(p.second) > 1, api_entries)
            @test isempty(narrative_docs)
            @test isempty(intra_dups)
            @test isempty(cross_dups)
        end

        @testset "3.3 AST Public Docstring Coverage & Hygiene (R5, R9, R12)" begin
            ast = scan_src_ast()
            V_src = Violation[]
            check_src_docstrings!(V_src, ast; strict_mode=false)
            zero_ratchet_rules = Set(["DOC_ATTACHED", "DOC_DETACHED", "DOC_MATH",
                                      "DOC_TRADEMARK", "DOC_TICKET"])
            hard_v = filter(v -> v.rule in zero_ratchet_rules, V_src)
            if !isempty(hard_v)
                for v in hard_v
                    println("  [T3.3] $(v.file):$(v.line) [$(v.rule)] $(v.msg)")
                end
            end
            @test length(ast.exports) > 1000
            @test !isempty(ast.publics)
            @test isempty(hard_v)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# Tier 4: Executable Examples & Full Documenter Build Harness
# -----------------------------------------------------------------------------

function run_tier4_tests()
    @testset "Tier 4: Executable Examples & Full Documenter Build" begin
        @testset "4.1 Example Verification Harness" begin
            cache_runner = joinpath(SUITE_DOCS_DIR, "build_cache.jl")
            cmd = if isfile(cache_runner)
                `$(Base.julia_cmd()) --project=$(SUITE_DOCS_DIR) $(cache_runner) --verify`
            else
                verifier = joinpath(SUITE_DOCS_DIR, "verify_examples.jl")
                `$(Base.julia_cmd()) --project=$(SUITE_DOCS_DIR) $(verifier) --all`
            end
            println("  Running: ", cmd)
            proc = run(pipeline(cmd; stdout=stdout, stderr=stderr); wait=true)
            @test proc.exitcode == 0
        end

        @testset "4.2 Full Documenter Build (make.jl with DOCS_DRAFT=false)" begin
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$(SUITE_DOCS_DIR) $(MAKE_JL)`,
                "DOCS_DRAFT" => "false",
            )
            println("  Running: ", cmd)
            proc = run(pipeline(cmd; stdout=stdout, stderr=stderr); wait=true)
            @test proc.exitcode == 0
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------

function main(args)
    tier1 = false
    tier2 = false
    tier3 = false
    tier4 = false
    audit_mode = false

    if isempty(args)
        tier1 = true
        tier2 = true
        tier3 = true
    else
        i = 1
        while i <= length(args)
            a = args[i]
            if a == "--tier" && i < length(args)
                t = args[i + 1]
                t == "1" && (tier1 = true)
                t == "2" && (tier2 = true)
                t == "3" && (tier3 = true)
                t == "4" && (tier4 = true)
                i += 1
            elseif a == "--tier=1"
                tier1 = true
            elseif a == "--tier=2"
                tier2 = true
            elseif a == "--tier=3"
                tier3 = true
            elseif a == "--tier=4"
                tier4 = true
            elseif a in ("--all", "--all-tiers")
                tier1 = true; tier2 = true; tier3 = true; tier4 = true
            elseif a == "--audit"
                audit_mode = true
                tier1 = true; tier2 = true; tier3 = true
            end
            i += 1
        end
    end

    tier_names = String[]
    tier1 && push!(tier_names, "Tier 1 (Structural)")
    tier2 && push!(tier_names, "Tier 2 (Lint/Math/Code)")
    tier3 && push!(tier_names, "Tier 3 (Autodocs/AST API)")
    tier4 && push!(tier_names, "Tier 4 (Build/Exec)")

    println(BANNER)
    println("MacroEconometricModels.jl — Documentation Test Suite v2")
    println("Selected Tiers: ", join(tier_names, ", "))
    println("Mode: ", audit_mode ? "AUDIT (Report Only)" : "STRICT (Assert Failures)")
    println(BANNER)

    tier_results = Dict{String,Bool}()
    for (flag, label, fn) in ((tier1, "Tier 1", () -> run_tier1_tests(audit_mode)),
                              (tier2, "Tier 2", () -> run_tier2_tests(audit_mode)),
                              (tier3, "Tier 3", () -> run_tier3_tests(audit_mode)),
                              (tier4, "Tier 4", () -> run_tier4_tests()))
        flag || continue
        try
            fn()
            tier_results[label] = true
        catch e
            tier_results[label] = false
            !audit_mode && println("  $(label) encountered test failures: ", e)
        end
    end

    all_passed = all(values(tier_results))
    println("\n" * BANNER)
    println("Test Execution Summary:")
    for (tn, ok) in sort(collect(tier_results))
        println("  $(tn): ", ok ? "PASS ✓" : "FAIL ✗")
    end
    println(BANNER)

    if all_passed
        println("\n✓ All selected documentation tests PASSED.")
        exit(0)
    elseif audit_mode
        println("\n[AUDIT MODE] Completed with identified defects. (Exit code 0)")
        exit(0)
    else
        println("\n✗ Test suite failed. Fix identified defects above.")
        exit(1)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end

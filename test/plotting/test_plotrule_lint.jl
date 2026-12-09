# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
PDES-07 (#969) automated CI lint gate enforcing `docs/plotrule.md` source
invariants, strict RFC 8259 JSON payloads, valid band keys, non-duplicated
single-panel titles, malformed truncation-note hygiene, and zero third-party
software trademarks across `src/plotting/`.
"""

using Test, Random
using MacroEconometricModels
const M = MacroEconometricModels

isdefined(@__MODULE__, :check_plot) ||
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const _PLOT_TRADEMARK_RE = r"\b(stata|eviews|matlab|gretl|oxmetrics|spss|rats)\b"i

function _lint_plot_source(filename::AbstractString, text::AbstractString)::Vector{String}
    violations = String[]
    bname = basename(String(filename))

    if !occursin("# Licensed under GPL-3.0-only. See LICENSE for details.", text)
        push!(violations, "$bname: missing GPL-3.0-only license header")
    end

    for (lineno, line) in enumerate(eachsplit(text, '\n'))
        code_part = replace(line, r"#.*$" => "")
        if !(bname in ("render.jl", "render_core.jl", "render_charts.jl"))
            if occursin(r"\bfunction\s+_render_[A-Za-z0-9_]*_js\b", code_part)
                push!(violations, "$bname:$lineno: _render_*_js defined outside render.jl")
            end
            if occursin("<script", code_part)
                push!(violations, "$bname:$lineno: <script> tag defined outside render.jl")
            end
        end
        if occursin(r"(?<![A-Za-z0-9_\.])error\(", code_part)
            push!(violations, "$bname:$lineno: bare error() call (use typed MacroModelError / ArgumentError)")
        end
        if occursin(r"@assert\b", code_part)
            push!(violations, "$bname:$lineno: @assert macro forbidden")
        end
        if bname != "types.jl" && occursin(r"\b_PLOT_COLORS\b", code_part)
            push!(violations, "$bname:$lineno: legacy _PLOT_COLORS reference outside types.jl")
        end
    end

    tm = match(_PLOT_TRADEMARK_RE, text)
    if tm !== nothing
        push!(violations, "$bname: forbidden third-party trademark token '$(tm.match)'")
    end
    return violations
end

function _lint_rendered_plot(p::PlotOutput)::Vector{String}
    violations = String[]
    html = p.html

    if occursin("(raise with =)", html)
        push!(violations, "rendered plot contains malformed truncation string '(raise with =)'")
    end

    if count("<div class=\"panel\">", html) == 1
        m_ft = match(r"<div class=\"figure-title\">([^<]+)</div>", html)
        m_pt = match(r"<div class=\"panel-title\">([^<]+)</div>", html)
        if m_ft !== nothing && m_pt !== nothing && strip(m_ft.captures[1]) == strip(m_pt.captures[1])
            push!(violations, "single-panel duplicate title: '$(strip(m_ft.captures[1]))'")
        end
    end

    # Parse JSON blocks panel-by-panel (`const data = ...`, `series`, `bands`, `refLines`)
    blocks = extract_json_blocks(html)
    panel_data = nothing
    for (nm, lit) in blocks
        nm in ("data", "series", "bands", "refLines") || continue
        parsed = try
            assert_strict_json(lit)
        catch e
            push!(violations, "invalid strict JSON in const $nm: $(sprint(showerror, e))")
            nothing
        end
        parsed === nothing && continue
        if nm == "data" && parsed isa AbstractVector
            panel_data = parsed
        elseif nm == "bands" && parsed isa AbstractVector
            for b in parsed
                if !(b isa AbstractDict)
                    push!(violations, "bands entry is not a JSON object")
                    continue
                end
                if !haskey(b, "lo_key") || !haskey(b, "hi_key")
                    push!(violations, "band entry missing lo_key/hi_key keys: $(keys(b))")
                    continue
                end
                if panel_data !== nothing && !isempty(panel_data)
                    row1 = panel_data[1]
                    if row1 isa AbstractDict
                        lk = String(b["lo_key"]); hk = String(b["hi_key"])
                        (haskey(row1, lk) && haskey(row1, hk)) ||
                            push!(violations, "band keys ($lk, $hk) missing from panel data row")
                    end
                end
            end
        end
    end
    return violations
end

@testset "PDES-07 plotrule.md Lint Gate (#969)" begin
    rng = Xoshiro(969)

    @testset "Source invariants across all src/plotting/**/*.jl" begin
        plot_dir = joinpath(dirname((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end)), "src", "plotting")
        jl_files = String[]
        for (root, _, files) in walkdir(plot_dir)
            for f in files
                endswith(f, ".jl") && push!(jl_files, joinpath(root, f))
            end
        end
        sort!(jl_files)
        @test !isempty(jl_files)
        all_violations = String[]
        for path in jl_files
            rel = replace(relpath(path, plot_dir), '\\' => '/')
            txt = read(path, String)
            append!(all_violations, _lint_plot_source(rel, txt))
        end
        @test isempty(all_violations)
    end

    @testset "Rendered HTML / JSON invariants across dispatches" begin
        Y = randn(rng, 40, 2)
        vd = estimate_var(Y, 1)
        io_w = load_example(:wiot)
        ar = estimate_arima(cumsum(randn(rng, 50)) .+ 0.2 .* randn(rng, 50), 1, 0, 0)
        g = estimate_garch(randn(rng, 80), 1, 1)
        X_reg = hcat(ones(40), randn(rng, 40, 2))
        reg = estimate_reg(X_reg * [1.0, 0.5, -0.3] .+ 0.2 .* randn(rng, 40), X_reg)
        did = M.DIDResult{Float64}(
            [0.1, 0.5, 0.4, 0.3], [0.1, 0.1, 0.1, 0.1],
            [-0.1, 0.3, 0.2, 0.1], [0.3, 0.7, 0.6, 0.5], [-2, 0, 1, 2], -1,
            nothing, nothing, 0.35, 0.05, 500, 50, 25, 25, :twfe,
            "y", "d", :notyettreated, :unit, 0.95, nothing, :universal, fill(false, 4), "y", nothing)
        nc_mod = estimate_nowcast_dfm(randn(rng, 20, 3), 2, 1; r=1, p=1)
        nr = nowcast(nc_mod)
        tvp = TVPVARPosterior{Float64}(
            0.05 .* randn(rng, 6, 20, 6), 0.05 .* randn(rng, 6, 20, 1),
            -0.5 .+ 0.2 .* randn(rng, 6, 20, 2), fill(0.01, 6, 6, 6),
            fill(0.01, 6, 1, 1), fill(0.02, 6, 2), randn(rng, 24, 2),
            1, 2, 20, 3, true, true, ["y1", "y2"])
        ar_ci = AndersonRubinCI{Float64}(
            [(-0.4, 0.8)], false, false, true, 0.95, 3.84,
            -1.0, 1.5, 0.0, 0.7, 0.35, 1, :chi2, "x1")

        samples = PlotOutput[
            plot_result(irf(vd, 6)),
            plot_result(fevd(vd, 6)),
            plot_result(historical_decomposition(vd, 20); var=1),
            plot_result(forecast(vd, 4); history=vd.Y, n_history=10),
            plot_result(filter_hp(Y[:, 1])),
            plot_result(reg; view=:diagnostics),
            plot_result(did),
            plot_result(io_multipliers(io_w)),
            plot_result(ras([2.0 1.0; 1.0 2.0], [4.0, 5.0], [3.0, 6.0])),
            plot_result(ar; view=:roots),
            plot_result(g),
            plot_result(nr),
            plot_result(tvp),
            plot_result(ar_ci),
        ]
        for (idx, p) in enumerate(samples)
            vs = _lint_rendered_plot(p)
            @test isempty(vs)
        end
    end

    @testset "Negative lint injections detect violations deterministically" begin
        gpl = "# Licensed under GPL-3.0-only. See LICENSE for details.\n"
        @test !isempty(_lint_plot_source("bad_hdr.jl", "x = 1\n"))
        @test !isempty(_lint_plot_source("bad_col.jl", gpl * "c = _PLOT_COLORS[4]\n"))
        @test !isempty(_lint_plot_source("bad_rnd.jl", gpl * "function _render_custom_js() end\n"))
        @test !isempty(_lint_plot_source("bad_scr.jl", gpl * "s = \"<script>alert(1)</script>\"\n"))
        @test !isempty(_lint_plot_source("bad_err.jl", gpl * "error(\"boom\")\n"))
        @test !isempty(_lint_plot_source("bad_ass.jl", gpl * "@assert 1 == 2\n"))
        @test !isempty(_lint_plot_source("bad_tm.jl", gpl * "# Stata style chart\n"))

        dup_html = "<div class=\"figure-title\">Same</div>\n<div class=\"panel\"><div class=\"panel-title\">Same</div></div>"
        @test !isempty(_lint_rendered_plot(PlotOutput(dup_html)))

        bad_trunc = "<div>Showing 5 of 10 (raise with =)</div>"
        @test !isempty(_lint_rendered_plot(PlotOutput(bad_trunc)))

        bad_band = """
        <script>
        const data = [{"x":1,"y":2.0}];
        const bands = [{"key":"y","lower":"lo","upper":"hi"}];
        </script>
        """
        @test !isempty(_lint_rendered_plot(PlotOutput(bad_band)))
    end

    @testset "API-06 (#1028) plot_result contract" begin
        banned_plot_kws = Set([
            :level, :acf_lags, :max_pts, :max_eig, :shock_index,
            :variable_names, :varnames, :n_periods, :max_bins, :qs,
            :ci, :H, :h, :mode, :type, :bins,
        ])
        bad_kw = String[]
        missing_core = String[]
        for m in methods(plot_result)
            kws = Set(Symbol(replace(string(k), "..." => "")) for k in Base.kwarg_decl(m))
            for b in banned_plot_kws
                b in kws && push!(bad_kw, "$(m.file):$(m.line) -> :$b")
            end
            if !(:kwargs in kws)
                (:title in kws && :save_path in kws) ||
                    push!(missing_core, "$(m.file):$(m.line) missing title/save_path: $(sort(collect(kws)))")
            end
        end
        @test isempty(bad_kw)
        @test isempty(missing_core)
    end
end

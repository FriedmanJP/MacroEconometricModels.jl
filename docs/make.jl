# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Re-exec at -O0 when launched directly at default -O2: cuts one-shot Documenter
# + ForwardDiff/Optim compilation overhead by ~3-4x with zero runtime penalty.
if abspath(PROGRAM_FILE) == (@__FILE__) && Base.JLOptions().opt_level > 0 && get(ENV, "_DOCS_O0", "0") != "1"
    env_map = copy(ENV)
    env_map["_DOCS_O0"] = "1"
    run(setenv(`$(Base.julia_cmd()) -O0 --startup-file=no --project=$(@__DIR__) $(@__FILE__) $(ARGS)`, env_map))
    exit(0)
end

using Documenter
using DocumenterCitations
using MacroEconometricModels

include(joinpath(@__DIR__, "build_cache.jl"))

# Sync docs/src/references.bib programmatically from data/references.toml
sync_references_bib!()

const IS_CI = get(ENV, "CI", "false") == "true"
const DOCS_DRAFT = get(ENV, "DOCS_DRAFT", "false") == "true"
const DOCS_CACHE = get(ENV, "DOCS_CACHE", "true") == "true"

if !DOCS_DRAFT && DOCS_CACHE
    warm_doc_cache!()
    install_cached_expanders!()
end

DocMeta.setdocmeta!(
    MacroEconometricModels,
    :DocTestSetup,
    :(using MacroEconometricModels);
    recursive=true,
)

const BIB = CitationBibliography(
    joinpath(@__DIR__, "src", "references.bib");
    style=:authoryear,
)

makedocs(;
    draft=DOCS_DRAFT,
    doctest=IS_CI,
    highlightsig=false,
    modules=[MacroEconometricModels, MacroEconometricModels.Presets],
    plugins=[BIB],
    authors="Wookyung Chung <chung@friedman.jp>",
    remotes=Dict(
        dirname(@__DIR__) => (
            Documenter.Remotes.GitHub("FriedmanJP", "MacroEconometricModels.jl"),
            "main",
        ),
    ),
    sitename="MacroEconometricModels.jl",
    format=Documenter.HTML(;
        prettyurls=IS_CI,
        canonical="https://api.friedman.jp/MacroEconometricModels.jl",
        edit_link="main",
        assets=["assets/custom.css", "assets/theme-toggle.js"],
        size_threshold=900 * 1024,
        mathengine=Documenter.KaTeX(),
        repolink="https://github.com/FriedmanJP/MacroEconometricModels.jl",
    ),
    pages=[
        "Home" => "index.md",
        "Getting Started" => [
            "Installation & First Model" => "getting_started.md",
            "Choosing a Method" => "method_guide.md",
            "Data Management" => "data.md",
            "Simulation (DGPs)" => "simulation.md",
        ],
        "Univariate Models" => [
            "Filters & Decomposition" => [
                "Time Series Filters" => "filters.md",
                "X-13ARIMA-SEATS" => "x13.md",
                "Spectral Analysis" => "spectral.md",
                "Nonparametric Regression & Density" => "nonparametric.md",
            ],
            "Parametric Time Series" => [
                "ARIMA" => "arima.md",
                "State-Space Models" => "statespace.md",
                "Volatility Models" => "volatility.md",
            ],
        ],
        "Multivariate Models" => [
            "Vector Autoregressions & Cointegration" => [
                "VAR" => "manual.md",
                "Bayesian VAR" => "bayesian.md",
                "VECM" => "vecm.md",
                "ARDL & Bounds Test" => "ardl.md",
                "Cointegrating Regression" => "cointreg.md",
            ],
            "Local Projections & Factor Models" => [
                "Local Projections" => "lp.md",
                "Factor Models" => "factormodels.md",
                "FAVAR" => "favar.md",
            ],
        ],
        "Nonlinear Time Series" => [
            "Threshold & SETAR" => "nonlinear.md",
        ],
        "Cross-Section Models" => [
            "Linear & Quantile Regression" => "regression.md",
            "Binary Choice Models" => "binary_choice.md",
            "Ordered & Multinomial Choice" => "ordered_multinomial.md",
        ],
        "Panel Data Models" => [
            "Panel Regression" => "panel_reg.md",
            "Panel VAR" => "pvar.md",
            "Difference-in-Differences" => "did.md",
            "Event Studies" => "event_study.md",
        ],
        "GMM & SMM" => "gmm.md",
        "DSGE Models" => [
            "Overview" => "dsge.md",
            "Solvers & Constraints" => [
                "Linear Solvers" => "dsge_linear.md",
                "Nonlinear Methods" => "dsge_nonlinear.md",
                "Constraints" => "dsge_constraints.md",
            ],
            "Estimation & Tracking" => [
                "Estimation" => "dsge_estimation.md",
                "Historical Decomposition" => "dsge_hd.md",
            ],
            "Heterogeneity & Continuous Time" => [
                "Overview" => "dsge_heterogeneity.md",
                "Heterogeneous Agents" => "dsge_ha.md",
                "Overlapping Generations" => "dsge_olg.md",
                "Continuous Time" => "dsge_continuous.md",
            ],
        ],
        "Input-Output Analysis" => [
            "Overview" => "io.md",
            "Classical Analysis" => "io_classical.md",
            "Environmental Extensions" => "io_environmental.md",
            "MRIO Trade Accounting" => "io_mrio.md",
            "Baqaee & Farhi (2019)" => "io_baqaee_farhi.md",
            "Downloading Data" => "io_download.md",
        ],
        "Policy Counterfactuals" => [
            "Overview" => "counterfactual.md",
            "Rule Counterfactuals (McKay-Wolf)" => "counterfactual_rules.md",
            "Optimal Policy Perturbations (Barnichon-Mesters)" => "counterfactual_opp.md",
            "Model Bank & Diagnostics (CMW)" => "counterfactual_bank.md",
            "Rational Inattention" => "rational_inattention.md",
        ],
        "Structural Analysis" => [
            "Structural Identification" => "structural_identification.md",
            "Proxy SVAR" => "id_proxy.md",
            "AB-Model SVAR" => "id_ab.md",
            "Max-Share Identification" => "id_maxshare.md",
            "Statistical Identification" => [
                "Overview" => "nongaussian.md",
                "Non-Gaussian Methods" => "id_nongaussian.md",
                "Heteroskedasticity" => "id_heteroskedastic.md",
                "Time-Varying Volatility" => "id_tvv.md",
                "Stochastic Volatility SVAR" => "id_sv_svar.md",
                "Testing" => "id_testing.md",
            ],
            "Innovation Accounting" => [
                "Overview" => "innovation_accounting.md",
                "Impulse Responses" => "ia_irf.md",
                "Variance Decomposition" => "ia_fevd.md",
                "Historical Decomposition" => "ia_hd.md",
            ],
        ],
        "Nowcasting" => [
            "Overview" => "nowcast.md",
            "DFM Nowcasting" => "nowcast_dfm.md",
            "BVAR Nowcasting" => "nowcast_bvar.md",
            "Bridge Equations" => "nowcast_bridge.md",
            "News Decomposition" => "nowcast_news.md",
            "MIDAS Regression" => "midas.md",
        ],
        "Forecast Evaluation" => "forecast_evaluation.md",
        "Hypothesis Tests" => [
            "Overview" => "tests.md",
            "Unit Root & Cointegration" => [
                "Unit Root & Cointegration" => "tests_unitroot.md",
                "Advanced Unit Root" => "tests_unitroot_advanced.md",
                "Residual-Based Cointegration" => "tests_cointegration.md",
            ],
            "Breaks & Diagnostics" => [
                "Structural Breaks" => "tests_breaks.md",
                "Panel Tests" => "tests_panel.md",
                "Model Diagnostics" => "tests_diagnostics.md",
            ],
        ],
        "Visualization" => "plotting.md",
        "Project" => [
            "Notation" => "notation.md",
            "Bibliography" => "bibliography.md",
            "Changelog" => "changelog.md",
            "How to Cite" => "citation.md",
        ],
        "API Reference" => [
            "Overview" => "api.md",
            "Data & Simulation" => [
                "Data Management" => "api/data.md",
                "Simulation" => "api/simulation.md",
            ],
            "Time Series & Regression" => [
                "Univariate Models" => "api/univariate.md",
                "Multivariate Models" => "api/multivariate.md",
                "Cross-Sectional Models" => "api/cross_section.md",
                "Panel Models" => "api/panel.md",
            ],
            "Structural & Macro Models" => [
                "DSGE Models" => "api/dsge.md",
                "Input-Output Analysis" => "api/io.md",
                "Structural & Statistical Identification" => "api/structural.md",
                "Policy Counterfactuals" => "api/counterfactual.md",
            ],
            "Inference & System" => [
                "GMM & SMM" => "api/gmm.md",
                "Hypothesis Tests" => "api/tests.md",
                "Nowcasting" => "api/nowcasting.md",
                "Forecast Evaluation" => "api/forecast_evaluation.md",
                "Visualization" => "api/visualization.md",
                "Utilities & Display" => "api/utilities.md",
            ],
        ],
    ],
    checkdocs=(IS_CI || DOCS_DRAFT) ? :exports : :none,
)

# Post-build asset diet: remove unused Catppuccin theme stylesheets (~1.6 MB) and
# strip their alternate <link>/<option> tags so built HTML has zero broken links.
function _strip_unused_themes!(build_dir::AbstractString)
    themes_dir = joinpath(build_dir, "assets", "themes")
    if isdir(themes_dir)
        for f in readdir(themes_dir; join=true)
            startswith(basename(f), "catppuccin-") && rm(f; force=true)
        end
    end
    for (root, _, files) in walkdir(build_dir), f in files
        endswith(f, ".html") || continue
        p = joinpath(root, f)
        txt = read(p, String)
        hend = findfirst("</head>", txt)
        head_end = hend === nothing ? lastindex(txt) : last(hend)
        head_slice = SubString(txt, 1, head_end)
        occursin("catppuccin-", head_slice) || continue
        cleaned_head = replace(
            head_slice,
            r"<link\b[^>]*catppuccin-[^>]*>" => "",
            r"<option\b[^>]*value=\"catppuccin-[^\"]*\"[^>]*>[^<]*</option>" => "",
        )
        if cleaned_head != head_slice
            write(p, string(cleaned_head, SubString(txt, nextind(txt, head_end), lastindex(txt))))
        end
    end
    return nothing
end

# Compact search_index.js (< 2.0 MB budget) while keeping 100% of searchable
# entries (category, location, page, title) and whole-word prose previews.
function _compact_search_index!(build_dir::AbstractString)
    idx_path = joinpath(build_dir, "search_index.js")
    isfile(idx_path) || return nothing
    raw = read(idx_path, String)
    brace = findfirst('{', raw)
    brace === nothing && return nothing
    payload = rstrip(raw[brace:end], (';', ' ', '\t', '\r', '\n'))
    obj = Documenter.JSON.parse(payload)
    docs = get(obj, "docs", nothing)
    docs === nothing && return nothing
    for entry in docs
        txt = String(get(entry, "text", ""))
        isempty(txt) && continue
        txt = replace(txt, r"[─│┌┐└┘├┤┬┴┼═║╔╗╚╝╠╣╦╩╬]+" => " ")
        txt = strip(replace(txt, r"\s+" => " "))
        max_chars = get(entry, "category", "") == "section" ? 240 : 280
        if length(txt) > max_chars
            cut = first(txt, max_chars)
            sp = findlast(' ', cut)
            txt = (sp !== nothing && sp > prevind(cut, lastindex(cut), 60)) ?
                strip(cut[1:prevind(cut, sp)]) : cut
        end
        entry["text"] = String(txt)
    end
    write(idx_path, "var documenterSearchIndex = " * Documenter.JSON.json(obj) * "\n")
    return nothing
end

_strip_unused_themes!(joinpath(@__DIR__, "build"))
_compact_search_index!(joinpath(@__DIR__, "build"))

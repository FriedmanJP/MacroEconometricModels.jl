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
        "I. Getting Started" => [
            "Installation & First Workflow" => "getting_started.md",
            "Choosing a Method" => "choosing_a_model.md",
            "Upgrading to v2.0.0" => "migration_v2.md",
        ],
        "II. Data & Simulation" => [
            "Data Containers & Tables" => "data_containers.md",
            "Datasets & Transformations" => "datasets_transforms.md",
            "Synthetic DGPs" => "simulation_dgp.md",
        ],
        "III. Univariate Time Series" => [
            "Filters & Seasonal Adjustment" => "filters_seasonal.md",
            "Spectral Analysis" => "spectral.md",
            "ARIMA & State-Space" => "arima_statespace.md",
            "Univariate Volatility & SV" => "volatility.md",
            "Nonlinear Time Series" => "nonlinear_ts.md",
            "ARDL, MIDAS & Cointegrating Reg" => "ardl_midas_cointreg.md",
            "Forecast Evaluation" => "forecast_evaluation.md",
        ],
        "IV. Multivariate Time Series" => [
            "VAR, BVAR, TVP & Quantile VAR" => "var_bvar.md",
            "VECM & Panel VAR" => "vecm_pvar.md",
            "SVAR Identification" => "svar_identification.md",
            "Statistical & SVARMA Identification" => "statistical_identification.md",
            "Innovation Accounting" => "innovation_accounting.md",
            "Local Projections" => "local_projections.md",
            "Factor Models & FAVAR" => "factor_favar.md",
            "Mixed-Frequency Nowcasting" => "nowcasting.md",
            "Multivariate GARCH" => "mgarch.md",
        ],
        "V. Regression, Panel & Causal" => [
            "Linear, IV, Quantile & Systems" => "linear_iv_systems.md",
            "Discrete Choice, LDV & Count" => "discrete_ldv.md",
            "Panel Regression" => "panel_models.md",
            "DiD, Event Studies & RDD" => "causal_inference.md",
            "GMM & SMM" => "gmm_smm.md",
            "Binscatter & Nonparametrics" => "nonparametric.md",
        ],
        "VI. Hypothesis Testing" => [
            "Unit Root, Long Memory & Bubbles" => "unit_root.md",
            "Cointegration Tests" => "cointegration_tests.md",
            "Structural Break Tests" => "structural_breaks.md",
            "Panel Tests" => "panel_tests.md",
            "Specification Diagnostics" => "specification_diagnostics.md",
        ],
        "VII. Structural Macro Models" => [
            "Macro DSL & Economy IR" => "dsl_overview.md",
            "Perturbation & Linear Solvers" => "solvers_perturbation.md",
            "Global, Constrained & PF Solvers" => "solvers_global.md",
            "Heterogeneous Agents" => "heterogeneous_agents.md",
            "OLG & Continuous Time" => "olg_continuous_time.md",
            "Structural Estimation & Filtering" => "structural_estimation.md",
            "Rational Inattention" => "rational_inattention.md",
            "Policy Counterfactuals" => "policy_counterfactuals.md",
            "Extending Blocks & Agents" => "extending_blocks.md",
            "v1 to v2 Migration Cookbook" => "dsge_migration_v2.md",
        ],
        "VIII. Input-Output Analysis" => [
            "Classical, Regional & Environmental" => "io_classical_env.md",
            "MRIO & GVC Accounting" => "io_mrio.md",
            "Production Networks (Baqaee-Farhi)" => "io_baqaee_farhi.md",
            "Official IO Data & Balancing" => "io_data.md",
        ],
        "IX. Reporting, Plotting & Core" => [
            "Reporting, Tables & Citations" => "reporting_tables.md",
            "Visualization & PX Export" => "visualization.md",
            "Serialization v2 & Reproducibility" => "serialization_repro.md",
            "Diagnostics, Logging & Math" => "diagnostics_math.md",
        ],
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

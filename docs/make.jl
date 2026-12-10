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
include(joinpath(@__DIR__, "aea_citations.jl"))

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
    style=:aea,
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
        size_threshold_ignore=["api/multivariate.md", "api/structural.md", "bibliography.md"],
        mathengine=Documenter.KaTeX(),
        repolink="https://github.com/FriedmanJP/MacroEconometricModels.jl",
    ),
    pages=[
        "Home" => "index.md",
        "I. Getting Started" => [
            "Onboarding" => [
                "Installation" => "getting_started/installation.md",
                "First Empirical Workflow" => "getting_started/first_workflow.md",
                "Method Selection Guide" => "getting_started/choosing_a_model.md",
            ],
            "Version Migration" => [
                "Release v2.0.0 Migration Guide" => "getting_started/migration_v2.md",
                "Structural v2.0.0 Migration Cookbook" => "getting_started/dsge_migration_v2.md",
            ],
        ],
        "II. Data Architecture" => [
            "Typed Data Containers" => [
                "Time Series Containers" => "data/time_series_data.md",
                "Panel Data Containers" => "data/panel_data.md",
                "Cross-Section Containers" => "data/cross_section_data.md",
                "Tabular Interoperability" => "data/tables_interoperability.md",
            ],
            "Benchmark Datasets" => [
                "Macroeconomic Benchmark Datasets" => "data/macroeconomic_datasets.md",
                "Panel Benchmark Datasets" => "data/panel_datasets.md",
            ],
            "Data Transformations" => [
                "Stationarity Transformations" => "data/stationarity_transforms.md",
                "Missing Data Imputation" => "data/missing_data_imputation.md",
            ],
            "Synthetic Data Generators" => [
                "Time Series Data Generators" => "data/dgp_time_series.md",
                "Multivariate System Generators" => "data/dgp_multivariate.md",
                "Cross-Sectional Causal Generators" => "data/dgp_cross_sectional.md",
            ],
        ],
        "III. Univariate Time Series" => [
            "Trend-Cycle Decomposition" => [
                "Hodrick-Prescott Filtering" => "timeseries/hp_filter.md",
                "Band-Pass Filtering" => "timeseries/bandpass_filters.md",
                "Hamilton Regression Filter" => "timeseries/hamilton_filter.md",
                "Beveridge-Nelson Decomposition" => "timeseries/beveridge_nelson.md",
                "Seasonal Adjustment" => "timeseries/seasonal_adjustment.md",
            ],
            "Frequency-Domain Analysis" => [
                "Autocorrelation Analysis" => "timeseries/autocorrelation.md",
                "Spectral Density Estimation" => "timeseries/spectral_density.md",
                "Cross-Spectral Analysis" => "timeseries/cross_spectral.md",
            ],
            "Autoregressive State-Space Models" => [
                "ARIMA Models" => "timeseries/arima.md",
                "Seasonal ARIMA Models" => "timeseries/sarima.md",
                "Fractional Integration Models" => "timeseries/arfima.md",
                "Unobserved Components Models" => "timeseries/unobserved_components.md",
            ],
            "Conditional Volatility Models" => [
                "Standard GARCH Models" => "timeseries/arch_garch.md",
                "Asymmetric GARCH Models" => "timeseries/asymmetric_garch.md",
                "Long-Memory Volatility Models" => "timeseries/long_memory_garch.md",
                "GARCH-MIDAS Models" => "timeseries/garch_midas.md",
                "Stochastic Volatility Models" => "timeseries/stochastic_volatility.md",
            ],
            "Regime-Switching Time Series" => [
                "Threshold Autoregression" => "timeseries/threshold_ar.md",
                "Smooth-Transition Autoregression" => "timeseries/smooth_transition_ar.md",
                "Markov-Switching Autoregression" => "timeseries/markov_switching.md",
            ],
            "Single-Equation Dynamic Regressions" => [
                "Autoregressive Distributed Lag Models" => "timeseries/ardl.md",
                "Nonlinear ARDL Models" => "timeseries/nardl.md",
                "MIDAS Regression" => "timeseries/midas.md",
                "Single-Equation Cointegrating Regression" => "timeseries/cointegrating_regression.md",
            ],
            "Forecast Evaluation" => [
                "Point Forecast Accuracy" => "timeseries/forecast_accuracy.md",
                "Predictive Accuracy Comparison" => "timeseries/predictive_ability_tests.md",
                "Forecast Calibration" => "timeseries/forecast_calibration.md",
                "Forecast Combination" => "timeseries/forecast_combination.md",
            ],
        ],
        "IV. Multivariate Time Series" => [
            "Vector Autoregressions" => [
                "Reduced-Form Vector Autoregression" => "multivariate/var.md",
                "Bayesian Vector Autoregression" => "multivariate/bvar.md",
                "Conditional VAR Forecasting" => "multivariate/conditional_forecasting.md",
                "Time-Varying Parameter VAR" => "multivariate/tvp_var.md",
                "Mixed-Frequency Bayesian VAR" => "multivariate/mf_var.md",
                "Quantile Vector Autoregression" => "multivariate/quantile_var.md",
            ],
            "Cointegrated Vector Systems" => [
                "Vector Error Correction Models" => "multivariate/vecm.md",
                "Structural VECM" => "multivariate/svec.md",
            ],
            "Dynamic Panel Systems" => [
                "Dynamic Panel VAR" => "multivariate/panel_var.md",
            ],
            "Structural Shock Identification" => [
                "Zero-Restriction SVAR" => "multivariate/svar_zero_restrictions.md",
                "Sign-Restricted SVAR" => "multivariate/svar_sign_restrictions.md",
                "Narrative Sign Restrictions" => "multivariate/svar_narrative_restrictions.md",
                "Proxy SVAR" => "multivariate/svar_proxy.md",
                "Max-Share FEVD Identification" => "multivariate/svar_max_share.md",
            ],
            "Statistical Identification" => [
                "Non-Gaussian SVAR" => "multivariate/svar_nongaussian.md",
                "Heteroskedasticity-Based SVAR" => "multivariate/svar_heteroskedastic.md",
                "Non-Fundamental SVARMA" => "multivariate/svarma.md",
            ],
            "Innovation Accounting" => [
                "Impulse Response Analysis" => "multivariate/impulse_responses.md",
                "Forecast Error Variance Decomposition" => "multivariate/variance_decomposition.md",
                "Historical Shock Decomposition" => "multivariate/historical_decomposition.md",
            ],
            "Local Projections" => [
                "Linear Local Projections" => "multivariate/lp_standard.md",
                "Instrumental Variable Local Projections" => "multivariate/lp_iv.md",
                "State-Dependent Local Projections" => "multivariate/lp_state_dependent.md",
                "Smooth Local Projections" => "multivariate/lp_smooth.md",
                "Propensity-Score Local Projections" => "multivariate/lp_propensity.md",
                "Structural Local Projections" => "multivariate/lp_structural.md",
            ],
            "Factor Models" => [
                "Static Factor Models" => "multivariate/static_factors.md",
                "Dynamic Factor Models" => "multivariate/dynamic_factors.md",
                "Generalized Dynamic Factor Models" => "multivariate/generalized_dfm.md",
                "Quantile Factor Models" => "multivariate/quantile_factors.md",
                "Factor-Augmented VAR" => "multivariate/favar.md",
            ],
            "Mixed-Frequency Nowcasting" => [
                "Dynamic Factor Nowcasting" => "multivariate/nowcast_dfm.md",
                "Mixed-Frequency BVAR Nowcasting" => "multivariate/nowcast_bvar.md",
                "Bridge Equation Nowcasting" => "multivariate/nowcast_bridge.md",
                "Nowcast News Decomposition" => "multivariate/nowcast_news.md",
            ],
            "Multivariate Volatility" => [
                "Conditional Correlation GARCH" => "multivariate/dcc_garch.md",
                "BEKK Covariance GARCH" => "multivariate/bekk_garch.md",
            ],
        ],
        "V. Regression Econometrics" => [
            "Linear Regression" => [
                "Least Squares Regression" => "regression/ols_wls.md",
                "Instrumental Variables Regression" => "regression/instrumental_variables.md",
                "Quantile Regression" => "regression/quantile_regression.md",
                "Penalized Regression" => "regression/penalized_regression.md",
                "Outlier-Robust Regression" => "regression/robust_regression.md",
                "Simultaneous Equation Systems" => "regression/equation_systems.md",
            ],
            "Discrete Choice Models" => [
                "Binary Choice Models" => "regression/binary_choice.md",
                "Ordered Choice Models" => "regression/ordered_choice.md",
                "Multinomial Choice Models" => "regression/multinomial_choice.md",
            ],
            "Limited Dependent Variables" => [
                "Censored Regression Models" => "regression/censored_regression.md",
                "Truncated Regression Models" => "regression/truncated_regression.md",
                "Sample Selection Models" => "regression/sample_selection.md",
                "Count Data Regression" => "regression/count_regression.md",
            ],
            "Panel Data Regression" => [
                "Static Linear Panel Models" => "regression/static_panel.md",
                "Panel Instrumental Variables" => "regression/panel_iv.md",
                "Dynamic Panel GMM" => "regression/dynamic_panel_gmm.md",
                "Pooled Mean Group Models" => "regression/pooled_mean_group.md",
                "Panel Binary Choice Models" => "regression/panel_binary_choice.md",
            ],
            "Causal Inference" => [
                "Staggered Difference-in-Differences" => "regression/difference_in_differences.md",
                "Event-Study Local Projections" => "regression/event_study_lp.md",
                "Regression Discontinuity Designs" => "regression/regression_discontinuity.md",
            ],
            "Moment Estimation" => [
                "Generalized Method of Moments" => "regression/gmm.md",
                "Simulated Method of Moments" => "regression/smm.md",
            ],
            "Nonparametric Estimation" => [
                "Covariate-Adjusted Binscatter" => "regression/binscatter.md",
                "Kernel Density Estimation" => "regression/kernel_density.md",
                "Local Polynomial Regression" => "regression/local_polynomial_regression.md",
                "Spline Series Regression" => "regression/spline_regression.md",
            ],
        ],
        "VI. Hypothesis Testing" => [
            "Unit Root Testing" => [
                "Classical Unit Root Tests" => "teststat/classical_unit_root.md",
                "Break-Robust Unit Root Tests" => "teststat/break_unit_root.md",
                "Variance Ratio Tests" => "teststat/variance_ratio.md",
                "Explosive Bubble Detection" => "teststat/explosive_bubbles.md",
            ],
            "Cointegration Testing" => [
                "System Cointegration Tests" => "teststat/johansen_cointegration.md",
                "Single-Equation Cointegration Tests" => "teststat/residual_cointegration.md",
                "Regime-Shift Cointegration Tests" => "teststat/regime_shift_cointegration.md",
            ],
            "Structural Break Testing" => [
                "Parameter Instability Tests" => "teststat/parameter_stability.md",
                "Multiple Structural Break Dating" => "teststat/multiple_break_dating.md",
            ],
            "Panel Specification Tests" => [
                "Panel Unit Root Tests" => "teststat/panel_unit_root.md",
                "Panel Cointegration Tests" => "teststat/panel_cointegration.md",
                "Panel Regression Diagnostics" => "teststat/panel_dependence_diagnostics.md",
            ],
            "Residual Diagnostics" => [
                "Serial Correlation Diagnostics" => "teststat/serial_correlation_tests.md",
                "Heteroskedasticity Diagnostics" => "teststat/heteroskedasticity_tests.md",
                "Distributional Goodness-of-Fit Tests" => "teststat/normality_tests.md",
                "Functional Form Diagnostics" => "teststat/functional_form_tests.md",
            ],
        ],
        "VII. Structural Macroeconomics" => [
            "Modeling Language" => [
                "Macro Modeling Language" => "structural/dsl_overview.md",
                "Custom Model Extensions" => "structural/extending_blocks.md",
            ],
            "Perturbation Solvers" => [
                "First-Order Linear Perturbation" => "structural/first_order_perturbation.md",
                "Higher-Order Pruned Perturbation" => "structural/higher_order_perturbation.md",
                "Recursive Preference Perturbation" => "structural/epstein_zin_perturbation.md",
                "State-Space Invertibility Diagnostics" => "structural/abcd_invertibility.md",
            ],
            "Global Nonlinear Solvers" => [
                "Spectral Projection Solvers" => "structural/spectral_projection.md",
                "Discrete Dynamic Programming" => "structural/discrete_dynamic_programming.md",
                "Occasionally Binding Constraints" => "structural/occbin.md",
                "Deterministic Perfect Foresight" => "structural/perfect_foresight.md",
            ],
            "Heterogeneous-Agent Economies" => [
                "Idiosyncratic Agent Problems" => "structural/idiosyncratic_agent_blocks.md",
                "Sequence-Space General Equilibrium" => "structural/sequence_space_jacobian.md",
                "Parametric Distribution Dynamics" => "structural/parametric_density_dynamics.md",
                "Continuous-Time HJB-KFE Economies" => "structural/continuous_time_ha.md",
                "Labor Search Economies" => "structural/search_matching_labor.md",
                "Sovereign Default Pricing" => "structural/sovereign_default.md",
            ],
            "Overlapping-Generations Economies" => [
                "Perpetual-Youth OLG Models" => "structural/perpetual_youth_olg.md",
                "Finite-Cohort Life-Cycle OLG" => "structural/lifecycle_olg.md",
            ],
            "Rational Inattention" => [
                "Linear-Quadratic-Gaussian Attention" => "structural/lqg_rational_inattention.md",
                "General-Equilibrium Attention" => "structural/equilibrium_attention.md",
                "Dynamic Rational Inattention" => "structural/dynamic_attention.md",
                "Sticky-Information Dynamics" => "structural/sticky_information.md",
                "Dispersed-Information Equilibrium" => "structural/dispersed_information.md",
            ],
            "Structural Estimation" => [
                "State-Space Likelihood Estimation" => "structural/state_space_likelihood.md",
                "Sequential Monte Carlo Estimation" => "structural/sequential_monte_carlo.md",
                "DSGE-VAR Prior Estimation" => "structural/dsge_var.md",
                "Impulse-Response Minimum-Distance Estimation" => "structural/impulse_response_matching.md",
            ],
            "Policy Counterfactuals" => [
                "Sequence-Space Policy Counterfactuals" => "structural/sequence_space_counterfactuals.md",
                "Optimal Policy Perturbations" => "structural/optimal_policy_perturbations.md",
                "Multi-Model Robust Counterfactuals" => "structural/model_bank_counterfactuals.md",
            ],
        ],
        "VIII. Input-Output Economics" => [
            "Classical Input-Output Models" => [
                "Leontief Demand-Driven Analysis" => "io/leontief_demand.md",
                "Supply-Side Price Pass-Through" => "io/ghosh_price_models.md",
                "Sectoral Linkage Analysis" => "io/sectoral_linkages.md",
                "Environmentally Extended Accounts" => "io/environmental_accounts.md",
                "Structural Decomposition Analysis" => "io/structural_decomposition.md",
            ],
            "Multi-Regional Trade Accounting" => [
                "Multi-Regional Input-Output Systems" => "io/mrio_systems.md",
                "Global Value Chain Decomposition" => "io/gvc_decomposition.md",
            ],
            "Nonlinear Production Networks" => [
                "Macroeconomic Production Networks" => "io/baqaee_farhi_aggregation.md",
                "Nonlinear Network Equilibrium" => "io/nonlinear_network_equilibrium.md",
                "Distorted Network Misallocation" => "io/network_misallocation.md",
            ],
            "Official Table Acquisition" => [
                "Official Input-Output Databases" => "io/official_io_databases.md",
                "Biproportional Matrix Balancing" => "io/matrix_balancing.md",
            ],
        ],
        "IX. Runtime Infrastructure" => [
            "Publication Reporting" => [
                "Formatted Estimation Tables" => "infrastructure/estimation_reporting.md",
                "Result Table Extraction" => "infrastructure/tidy_result_tables.md",
                "Runtime Method Citations" => "infrastructure/runtime_citations.md",
            ],
            "Graphics Engine" => [
                "Unified Result Plotting" => "infrastructure/interactive_plotting.md",
                "Publication Figure Export" => "infrastructure/publication_figure_export.md",
            ],
            "Core Runtime" => [
                "Model Serialization" => "infrastructure/model_serialization.md",
                "Reproducibility Provenance" => "infrastructure/reproducibility_provenance.md",
                "Error Taxonomy" => "infrastructure/error_diagnostics.md",
            ],
            "Numerical Kernels" => [
                "Linear Algebra Kernels" => "infrastructure/linear_kalman_kernels.md",
                "Nonlinear Numerical Solvers" => "infrastructure/nonlinear_optimization_quadrature.md",
            ],
        ],
        "X. Project Reference" => [
            "Notation" => "notation.md",
            "Bibliography" => "bibliography.md",
            "Changelog" => "changelog.md",
            "How to Cite" => "citation.md",
        ],
        "XI. API Reference" => [
            "Overview" => "api.md",
            "Core Infrastructure" => "api/core.md",
            "Numerical Kernels" => "api/math.md",
            "Data Architecture" => "api/data.md",
            "Univariate Time Series" => "api/timeseries.md",
            "Multivariate Time Series" => "api/multivariate.md",
            "Regression Econometrics" => "api/regression.md",
            "Hypothesis Testing" => "api/teststat.md",
            "Structural Macroeconomics" => "api/structural.md",
            "Input-Output Analysis" => "api/io.md",
            "Publication Reporting" => "api/reporting.md",
            "Graphics Engine" => "api/plotting.md",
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
        max_chars = get(entry, "category", "") == "section" ? 180 : 220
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

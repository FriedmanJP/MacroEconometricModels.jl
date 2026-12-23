# [MacroEconometricModels.jl](@id home)

*Pure-Julia macroeconometrics, time-series, regression, panel, input-output, and structural equilibrium modeling.*

**MacroEconometricModels.jl** provides a unified, reproducible, high-performance framework for empirical and structural macroeconomics in Julia. A single `using MacroEconometricModels` brings all 11 pillars into scope: from typed data containers, hypothesis tests, and univariate filters through multivariate systems, structural identification, regression, panel, causal inference, input-output production networks, and domain-agnostic representative- and heterogeneous-agent equilibrium models to publication tables, static and interactive graphics, and versioned persistence.

- New to the package? Start with [Installation](@ref installation) and [First Empirical Workflow](@ref first_workflow).
- Know the empirical or theoretical question, not the function name? Use [Method Selection Guide](@ref choosing_a_model).
- Upgrading existing `v1.x` scripts? Read [Release v2.0.0 Migration Guide](@ref migration_v2) and [Structural v2.0.0 Migration Cookbook](@ref dsge_migration_v2).

## Eleven-Pillar Architecture

The `src/` codebase is organized into **11 domain pillars** with explicit module boundaries and one cross-pillar naming and dispatch grammar:

| Pillar | Responsibility | Starting Manual Pages |
|---|---|---|
| `core` | Abstract hierarchies, `MacroModelError` exceptions, `ScopedValue` logging, JLD2 v2 serialization, `ReproManifest` v2 provenance, `StatsAPI` conformance, `AbstractInformationStructure` | [Model Serialization](@ref model_serialization), [Reproducibility Provenance](@ref reproducibility_provenance), [Error Taxonomy](@ref error_diagnostics) |
| `math` | Pure-Julia Kalman filter and RTS smoother, Dogleg trust-region root-finder, unified `Optim` facade, quadrature, HAC and long-run variance (`lrvar`, `lrcov`, `varhac`), RI linear algebra | [Linear Algebra Kernels](@ref linear_kalman_kernels), [Nonlinear Numerical Solvers](@ref nonlinear_optimization_quadrature) |
| `data` | Observation-major containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`), ergonomics, cross-section encoding and panel operators, reversible `DataTransform` pipelines, growth/rolling and frequency disaggregation, outlier screening, Little MCAR diagnostics, single and Rubin multiple imputation, public-domain and CC-BY-4.0 benchmark datasets, `dgp_*` simulators, `true_*` benchmarks | [Time Series Containers](@ref time_series_data), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Missing Data Imputation](@ref missing_data_imputation), [Time Series Data Generators](@ref dgp_time_series) |
| `timeseries` | Trend-cycle filters and pure-Julia X-13ARIMA-SEATS, spectral analysis, ARIMA/SARIMA/ARFIMA/state-space, Harvey Basic Structural Model, Durbin–Koopman simulation smoother, ARCH/GARCH/SV/GARCH-MIDAS, SETAR/STAR/Markov-switching, ARDL/NARDL/MIDAS/cointegrating regressions, forecast evaluation | [Hodrick-Prescott Filtering](@ref hp_filter), [Spectral Density Estimation](@ref spectral_density), [ARIMA Models](@ref arima), [Unobserved Components Models](@ref unobserved_components), [Standard GARCH Models](@ref arch_garch), [Markov-Switching Autoregression](@ref markov_switching), [Autoregressive Distributed Lag Models](@ref ardl), [Point Forecast Accuracy](@ref forecast_accuracy) |
| `multivariate` | VAR, QVAR, BVAR, TVP-VAR, MF-VAR; VECM, SVEC, Panel VAR; SVARMA; structural and statistical SVAR identification; generic `irf`/`fevd`/`historical_decomposition`/`forecast`/`nowcast`; Local Projections; static/dynamic/spectral/quantile Factors and FAVAR; mixed-frequency Nowcasting; MGARCH | [Reduced-Form Vector Autoregression](@ref var), [Vector Error Correction Models](@ref vecm), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Non-Gaussian SVAR](@ref svar_nongaussian), [Impulse Response Analysis](@ref impulse_responses), [Linear Local Projections](@ref lp_standard), [Static Factor Models](@ref static_factors), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Conditional Correlation GARCH](@ref dcc_garch) |
| `regression` | OLS/WLS/IV/2SLS/SUR/3SLS, quantile, penalized, robust regression; binary/ordered/multinomial/RI discrete choice, Tobit, Heckman, count models; static/dynamic/IV/PMG panel regression; staggered DiD, LP event studies, RDD; GMM/SMM; binscatter, KDE, local polynomial, splines | [Least Squares Regression](@ref ols_wls), [Binary Choice Models](@ref binary_choice), [Censored Regression Models](@ref censored_regression), [Static Linear Panel Models](@ref static_panel), [Staggered Difference-in-Differences](@ref difference_in_differences), [Generalized Method of Moments](@ref gmm), [Covariate-Adjusted Binscatter](@ref binscatter) |
| `teststat` | Verb-first `test_<name>` suite for unit roots, breaks, bubbles, cointegration, panel unit roots and cointegration, causality, normality, EDF, variance-ratio, LR/LM, ARCH-LM, and regression diagnostics | [Classical Unit Root Tests](@ref classical_unit_root), [System Cointegration Tests](@ref johansen_cointegration), [Multiple Structural Break Dating](@ref multiple_break_dating), [Panel Unit Root Tests](@ref panel_unit_root), [Serial Correlation Diagnostics](@ref serial_correlation_tests) |
| `structural` | Domain-agnostic `@block`/`@model`/`@agent`/`Economy` DSL with zero-`eval` `TapeKernel` lowering; perturbation (incl. Epstein–Zin), global, constrained, and OccBin solvers; HA (SSJ, Reiter, Krusell–Smith, DCEGM, Winberry), continuous-time HJB–KFE, labor search, sovereign default, and OLG; `@observe`/`@priors`/`EstimationProblem` and ABCD invertibility; Rational Inattention, sticky, and dispersed information; policy counterfactuals (modesty, Lucas wedge, ZLB LCP) | [Macro Modeling Language](@ref dsl_overview), [First-Order Linear Perturbation](@ref first_order_perturbation), [Spectral Projection Solvers](@ref spectral_projection), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Perpetual-Youth OLG Models](@ref perpetual_youth_olg), [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals) |
| `io` | `IOData` container; Leontief and Ghosh models, multipliers, linkages, SDA, hypothetical extraction, RAS/GRAS balancing, environmental footprints; MRIO value-added trade accounting; Baqaee–Farhi nonlinear production networks; official IO loaders | [Leontief Demand-Driven Analysis](@ref leontief_demand), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Official Input-Output Databases](@ref official_io_databases) |
| `reporting` | Symmetric `report([io], x)` across text, LaTeX, and HTML backends, universal `Tables.jl` sources, `long_table`, `write_csv`, `coef_table`, `StatsAPI.coeftable`, `point_estimate`/`uncertainty_bounds`, and `refs([io], x)` | [Formatted Estimation Tables](@ref estimation_reporting), [Result Table Extraction](@ref tidy_result_tables), [Runtime Method Citations](@ref runtime_citations) |
| `plotting` | Unified `plot_result` dispatch emitting self-contained interactive HTML and pure-Julia static SVG (`render_svg`), PNG (`render_png`), and PDF (`render_pdf`) via `save_plot` | [Unified Result Plotting](@ref interactive_plotting), [Publication Figure Export](@ref publication_figure_export) |

## Research Domain Overview

### Data Architecture

Observation-major containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`) preserve variable names, calendar dates, frequencies, observation labels, survey weights, and transformation codes across 2D slicing, ergonomic subsetting, `Tables.jl` round-trips, and every estimation routine ([Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Tabular Interoperability](@ref tables_interoperability)). Public-domain and CC-BY-4.0 benchmark datasets spanning macro time series, longitudinal panels, county cross-sections, and official BEA/WIOD input-output accounts load offline via `load_example(...)` ([Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Panel Benchmark Datasets](@ref panel_datasets)). Composable reversible `DataTransform` pipelines (`scale_data`, `detrend_data`, `rebase_index`, `transform_tcode`, `invert_transform`), gap-safe growth/rolling operators, frequency aggregation and disaggregation (`compute_growth`, `rolling_stats`, `disaggregate_frequency`, `align_data`), cross-section encoding (`encode_dummies`, `add_interactions`, `add_polynomials`, `bin_quantiles`), panel operators (`transform_within`, `transform_fod`, `collapse_panel`, `add_event_time`), outlier screening (`detect_outliers`, `winsorize_data`), Little (1988) MCAR diagnostics (`diagnose_missing`, `test_mcar`), unified single imputation (`impute_data`), and Rubin/Barnard–Rubin multiple imputation (`impute_multiple`, `pool_mi`, `test_wald_mi`) complement reproducible `dgp_*` and `true_*` simulators ([Stationarity Transformations](@ref stationarity_transforms), [Missing Data Imputation](@ref missing_data_imputation), [Time Series Data Generators](@ref dgp_time_series), [Multivariate System Generators](@ref dgp_multivariate), [Cross-Sectional Causal Generators](@ref dgp_cross_sectional)).

### Univariate Time Series

Trend-cycle filters (`filter_hp`, `filter_hamilton`, `filter_beveridge_nelson`, `filter_baxter_king`, `filter_boosted_hp`, `filter_bandpass`, and pure-Julia `filter_x13`) share unified `trend`, `cycle`, `seasonal`, and `adjusted` accessors ([Hodrick-Prescott Filtering](@ref hp_filter), [Seasonal Adjustment](@ref seasonal_adjustment)). Frequency-domain tools cover autocorrelation, spectral density, and cross-spectral coherence ([Spectral Density Estimation](@ref spectral_density), [Cross-Spectral Analysis](@ref cross_spectral)). Parametric estimation spans ARIMA/SARIMA/ARFIMA and unobserved-components state-space models including Harvey Basic Structural Models (`estimate_basic_structural`) and Durbin–Koopman exact simulation smoothing (`kalman_simulation_smoother`) ([ARIMA Models](@ref arima), [Unobserved Components Models](@ref unobserved_components)), conditional and stochastic volatility ([Standard GARCH Models](@ref arch_garch), [Stochastic Volatility Models](@ref stochastic_volatility)), threshold/STAR/Markov-switching dynamics ([Markov-Switching Autoregression](@ref markov_switching)), dynamic single-equation ARDL/NARDL/MIDAS/FMOLS-CCR-DOLS regressions ([Autoregressive Distributed Lag Models](@ref ardl), [MIDAS Regression](@ref midas)), and forecast evaluation ([Predictive Accuracy Comparison](@ref predictive_ability_tests)).

### Multivariate Time Series

System estimators cover reduced-form VAR, Bayesian VAR, conditional forecasting, TVP-VAR, mixed-frequency BVAR, Quantile VAR, VECM/SVEC, and Dynamic Panel VAR ([Reduced-Form Vector Autoregression](@ref var), [Bayesian Vector Autoregression](@ref bvar), [Vector Error Correction Models](@ref vecm), [Dynamic Panel VAR](@ref panel_var)). Economic identification spans zero, sign, narrative, proxy, and max-share restrictions ([Zero-Restriction SVAR](@ref svar_zero_restrictions), [Sign-Restricted SVAR](@ref svar_sign_restrictions), [Proxy SVAR](@ref svar_proxy)), complemented by non-Gaussian, heteroskedastic, and non-fundamental SVARMA statistical identification ([Non-Gaussian SVAR](@ref svar_nongaussian), [Non-Fundamental SVARMA](@ref svarma)). Pure generics (`irf`, `fevd`, `historical_decomposition`, `forecast`, `nowcast`) operate uniformly across VARs, Local Projections, static/dynamic/spectral/quantile factor models, FAVARs, mixed-frequency nowcasters, and multivariate GARCH ([Impulse Response Analysis](@ref impulse_responses), [Linear Local Projections](@ref lp_standard), [Factor-Augmented VAR](@ref favar), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Conditional Correlation GARCH](@ref dcc_garch)).

### Regression Econometrics

Cross-sectional estimators include OLS/WLS, IV/2SLS, quantile, penalized, outlier-robust, and SUR/3SLS equation systems ([Least Squares Regression](@ref ols_wls), [Instrumental Variables Regression](@ref instrumental_variables), [Simultaneous Equation Systems](@ref equation_systems)), plus binary, ordered, multinomial/RI discrete choice, censored/truncated/selection, and count-data models ([Binary Choice Models](@ref binary_choice), [Sample Selection Models](@ref sample_selection), [Count Data Regression](@ref count_regression)). Longitudinal and causal inference span static FE/RE/FD/CRE panels, panel IV, Arellano–Bond/Blundell–Bond GMM, Pooled Mean Group, staggered DiD with HonestDiD sensitivity, event-study LPs, RDD, GMM/SMM, binscatter, KDE, local polynomial regression, and splines ([Static Linear Panel Models](@ref static_panel), [Dynamic Panel GMM](@ref dynamic_panel_gmm), [Staggered Difference-in-Differences](@ref difference_in_differences), [Generalized Method of Moments](@ref gmm), [Covariate-Adjusted Binscatter](@ref binscatter)).

### Hypothesis Testing

Every diagnostic test follows the verb-first `test_<name>` grammar and subtypes `StatsAPI.HypothesisTest`, covering classical and break-robust unit roots, variance ratios, explosive bubbles, system and single-equation cointegration, parameter stability and Bai–Perron multiple breaks, first- and second-generation panel unit-root and cointegration tests, and serial correlation, heteroskedasticity, normality, and functional-form residual diagnostics ([Classical Unit Root Tests](@ref classical_unit_root), [System Cointegration Tests](@ref johansen_cointegration), [Multiple Structural Break Dating](@ref multiple_break_dating), [Panel Unit Root Tests](@ref panel_unit_root), [Serial Correlation Diagnostics](@ref serial_correlation_tests)).

### Structural Macroeconomics

The domain-agnostic `@block`, `@model`, `@agent`, and `Economy` language compiles pure-data IR into zero-`eval` `TapeKernel` bytecode ([Macro Modeling Language](@ref dsl_overview), [Custom Model Extensions](@ref extending_blocks)). Solvers span first-, higher-order pruned, and Epstein–Zin recursive-preference perturbation, ABCD invertibility, spectral projection, discrete dynamic programming, OccBin, perfect foresight, heterogeneous-agent SSJ/Reiter/Krusell–Smith/DCEGM/Winberry/continuous-time HJB–KFE, labor search, sovereign default, perpetual-youth and life-cycle OLG, rational inattention, sticky and dispersed information, state-space MLE/SMC/SMC²/DSGE-VAR/IRF-matching estimation, and McKay–Wolf/Barnichon–Mesters/Caravello–McKay–Wolf policy counterfactuals with Leeper–Zha modesty diagnostics (`test_modesty`), Lucas-wedge decompositions (`lucas_wedge_decomposition`), and linear-complementarity ZLB paths ([First-Order Linear Perturbation](@ref first_order_perturbation), [Recursive Preference Perturbation](@ref epstein_zin_perturbation), [Occasionally Binding Constraints](@ref occbin), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Labor Search Economies](@ref search_matching_labor), [Sovereign Default Pricing](@ref sovereign_default), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Sticky-Information Dynamics](@ref sticky_information), [Dispersed-Information Equilibrium](@ref dispersed_information), [State-Space Likelihood Estimation](@ref state_space_likelihood), [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals)).

### Input-Output Economics

Accounting-validated `IOData` containers power Leontief demand and Ghosh price models, sectoral linkages, satellite environmental footprints, structural decomposition analysis, multi-regional KWW/GVC value-added trade accounting, nonlinear Baqaee–Farhi production networks with wedges and misallocation, official database loaders, and RAS/GRAS balancing ([Leontief Demand-Driven Analysis](@ref leontief_demand), [Global Value Chain Decomposition](@ref gvc_decomposition), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation), [Biproportional Matrix Balancing](@ref matrix_balancing)).

### Runtime Infrastructure

Symmetric `report([io], x)`, universal `Tables.jl` extraction (`coeftable`, `long_table`, `write_csv`), AEA runtime citations (`refs`), pure-Julia `PX` interactive and static SVG/PNG/PDF plotting (`plot_result`, `save_plot`), checksummed JLD2 v2 persistence (`save_model`, `load_model`), `ReproManifest` v2 provenance (`reproduce`), typed `MacroModelError` diagnostics, `ScopedValue` logging, and pure-Julia Kalman, HAC/LRV, optimization, and quadrature kernels operate uniformly across all pillars ([Formatted Estimation Tables](@ref estimation_reporting), [Unified Result Plotting](@ref interactive_plotting), [Model Serialization](@ref model_serialization), [Linear Algebra Kernels](@ref linear_kalman_kernels)).

## Core Guarantees

- **Minimum Julia version**: **Julia `1.13`** or newer (`Base.ScopedValues`, `:greedy` threading with thread-count-invariant `Xoshiro` sub-seeding, `Base.OncePerProcess`, `Base.Lockable`, and Julia `public` contracts).
- **Zero-`[weakdeps]` core guarantee**: Every core econometric, time-series, multivariate, regression, panel, input-output, and structural solver works out of the box with **zero optional weak dependencies installed** (built-in pure-Julia Dogleg trust-region solver, `Optim`, `NLopt`, `MadNLPCore` + `SuiteSparse` UMFPACK).
- **Optional `[weakdeps]` extensions**: `Distributed`, `NonlinearSolve`, `JuMP` + `Ipopt`, `JuMP` + `PATHSolver`, `XLSX`, and `ZipFile` live strictly in `[weakdeps]` and activate only when explicitly imported. See [Installation](@ref installation).

Install from the Julia General registry:

```julia
using Pkg
Pkg.add("MacroEconometricModels")
```

## Project Reference

- [Notation](@ref notation) — canonical mathematical symbols across all manual pages
- [Bibliography](@ref bibliography) — complete academic reference list in AEA style
- [Changelog](@ref changelog) — version history and breaking changes
- [How to Cite](@ref citation) — software citation and runtime `refs(...)` usage
- [API Reference](@ref api_page) — complete exported and `public` API reference across all 11 pillars

**MacroEconometricModels.jl** is released under the [GNU General Public License v3.0 (`GPL-3.0-only`)](https://www.gnu.org/licenses/gpl-3.0.en.html). Display the warranty disclaimer and redistribution terms at the REPL with `warranty()` and `conditions()`. Bundled datasets and vendored assets are documented in `DATA_LICENSES.md` and `THIRD_PARTY_LICENSES.md`.

## Contents

```@contents
Pages = [
    "getting_started/installation.md",
    "getting_started/first_workflow.md",
    "getting_started/choosing_a_model.md",
    "getting_started/migration_v2.md",
    "getting_started/dsge_migration_v2.md",
    "data/time_series_data.md",
    "data/panel_data.md",
    "data/cross_section_data.md",
    "data/tables_interoperability.md",
    "data/macroeconomic_datasets.md",
    "data/panel_datasets.md",
    "data/stationarity_transforms.md",
    "data/missing_data_imputation.md",
    "data/dgp_time_series.md",
    "data/dgp_multivariate.md",
    "data/dgp_cross_sectional.md",
    "timeseries/hp_filter.md",
    "timeseries/bandpass_filters.md",
    "timeseries/hamilton_filter.md",
    "timeseries/beveridge_nelson.md",
    "timeseries/seasonal_adjustment.md",
    "timeseries/autocorrelation.md",
    "timeseries/spectral_density.md",
    "timeseries/cross_spectral.md",
    "timeseries/arima.md",
    "timeseries/sarima.md",
    "timeseries/arfima.md",
    "timeseries/unobserved_components.md",
    "timeseries/arch_garch.md",
    "timeseries/asymmetric_garch.md",
    "timeseries/long_memory_garch.md",
    "timeseries/garch_midas.md",
    "timeseries/stochastic_volatility.md",
    "timeseries/threshold_ar.md",
    "timeseries/smooth_transition_ar.md",
    "timeseries/markov_switching.md",
    "timeseries/ardl.md",
    "timeseries/nardl.md",
    "timeseries/midas.md",
    "timeseries/cointegrating_regression.md",
    "timeseries/forecast_accuracy.md",
    "timeseries/predictive_ability_tests.md",
    "timeseries/forecast_calibration.md",
    "timeseries/forecast_combination.md",
    "multivariate/var.md",
    "multivariate/bvar.md",
    "multivariate/conditional_forecasting.md",
    "multivariate/tvp_var.md",
    "multivariate/mf_var.md",
    "multivariate/quantile_var.md",
    "multivariate/vecm.md",
    "multivariate/svec.md",
    "multivariate/panel_var.md",
    "multivariate/svar_zero_restrictions.md",
    "multivariate/svar_sign_restrictions.md",
    "multivariate/svar_narrative_restrictions.md",
    "multivariate/svar_proxy.md",
    "multivariate/svar_max_share.md",
    "multivariate/svar_nongaussian.md",
    "multivariate/svar_heteroskedastic.md",
    "multivariate/svarma.md",
    "multivariate/impulse_responses.md",
    "multivariate/variance_decomposition.md",
    "multivariate/historical_decomposition.md",
    "multivariate/lp_standard.md",
    "multivariate/lp_iv.md",
    "multivariate/lp_state_dependent.md",
    "multivariate/lp_smooth.md",
    "multivariate/lp_propensity.md",
    "multivariate/lp_structural.md",
    "multivariate/static_factors.md",
    "multivariate/dynamic_factors.md",
    "multivariate/generalized_dfm.md",
    "multivariate/quantile_factors.md",
    "multivariate/favar.md",
    "multivariate/nowcast_dfm.md",
    "multivariate/nowcast_bvar.md",
    "multivariate/nowcast_bridge.md",
    "multivariate/nowcast_news.md",
    "multivariate/dcc_garch.md",
    "multivariate/bekk_garch.md",
    "regression/ols_wls.md",
    "regression/instrumental_variables.md",
    "regression/quantile_regression.md",
    "regression/penalized_regression.md",
    "regression/robust_regression.md",
    "regression/equation_systems.md",
    "regression/binary_choice.md",
    "regression/ordered_choice.md",
    "regression/multinomial_choice.md",
    "regression/censored_regression.md",
    "regression/truncated_regression.md",
    "regression/sample_selection.md",
    "regression/count_regression.md",
    "regression/static_panel.md",
    "regression/panel_iv.md",
    "regression/dynamic_panel_gmm.md",
    "regression/pooled_mean_group.md",
    "regression/panel_binary_choice.md",
    "regression/difference_in_differences.md",
    "regression/event_study_lp.md",
    "regression/regression_discontinuity.md",
    "regression/gmm.md",
    "regression/smm.md",
    "regression/binscatter.md",
    "regression/kernel_density.md",
    "regression/local_polynomial_regression.md",
    "regression/spline_regression.md",
    "teststat/classical_unit_root.md",
    "teststat/break_unit_root.md",
    "teststat/variance_ratio.md",
    "teststat/explosive_bubbles.md",
    "teststat/johansen_cointegration.md",
    "teststat/residual_cointegration.md",
    "teststat/regime_shift_cointegration.md",
    "teststat/parameter_stability.md",
    "teststat/multiple_break_dating.md",
    "teststat/panel_unit_root.md",
    "teststat/panel_cointegration.md",
    "teststat/panel_dependence_diagnostics.md",
    "teststat/serial_correlation_tests.md",
    "teststat/heteroskedasticity_tests.md",
    "teststat/normality_tests.md",
    "teststat/functional_form_tests.md",
    "structural/dsl_overview.md",
    "structural/extending_blocks.md",
    "structural/first_order_perturbation.md",
    "structural/higher_order_perturbation.md",
    "structural/epstein_zin_perturbation.md",
    "structural/abcd_invertibility.md",
    "structural/spectral_projection.md",
    "structural/discrete_dynamic_programming.md",
    "structural/occbin.md",
    "structural/perfect_foresight.md",
    "structural/idiosyncratic_agent_blocks.md",
    "structural/sequence_space_jacobian.md",
    "structural/parametric_density_dynamics.md",
    "structural/continuous_time_ha.md",
    "structural/search_matching_labor.md",
    "structural/sovereign_default.md",
    "structural/perpetual_youth_olg.md",
    "structural/lifecycle_olg.md",
    "structural/lqg_rational_inattention.md",
    "structural/equilibrium_attention.md",
    "structural/dynamic_attention.md",
    "structural/sticky_information.md",
    "structural/dispersed_information.md",
    "structural/state_space_likelihood.md",
    "structural/sequential_monte_carlo.md",
    "structural/dsge_var.md",
    "structural/impulse_response_matching.md",
    "structural/sequence_space_counterfactuals.md",
    "structural/optimal_policy_perturbations.md",
    "structural/model_bank_counterfactuals.md",
    "io/leontief_demand.md",
    "io/ghosh_price_models.md",
    "io/sectoral_linkages.md",
    "io/environmental_accounts.md",
    "io/structural_decomposition.md",
    "io/mrio_systems.md",
    "io/gvc_decomposition.md",
    "io/baqaee_farhi_aggregation.md",
    "io/nonlinear_network_equilibrium.md",
    "io/network_misallocation.md",
    "io/official_io_databases.md",
    "io/matrix_balancing.md",
    "infrastructure/estimation_reporting.md",
    "infrastructure/tidy_result_tables.md",
    "infrastructure/runtime_citations.md",
    "infrastructure/interactive_plotting.md",
    "infrastructure/publication_figure_export.md",
    "infrastructure/model_serialization.md",
    "infrastructure/reproducibility_provenance.md",
    "infrastructure/error_diagnostics.md",
    "infrastructure/linear_kalman_kernels.md",
    "infrastructure/nonlinear_optimization_quadrature.md",
    "notation.md",
    "bibliography.md",
    "changelog.md",
    "citation.md",
    "api.md",
]
Depth = 1
```

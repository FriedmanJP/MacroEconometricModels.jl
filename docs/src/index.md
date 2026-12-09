# [MacroEconometricModels.jl](@id home)

*Pure-Julia macroeconometrics, time-series, regression, panel, input-output, and structural equilibrium modeling.*

**MacroEconometricModels.jl** provides a unified, reproducible, high-performance framework for empirical and structural macroeconomics in Julia. A single `using MacroEconometricModels` brings all 11 pillars into scope: from typed data containers, hypothesis tests, and univariate filters through multivariate systems, structural identification, regression, panel, causal inference, input-output production networks, and domain-agnostic representative- and heterogeneous-agent equilibrium models to publication tables, static and interactive graphics, and versioned persistence.

- New to the package? Start with [Installation & First Workflow](@ref getting_started).
- Know the empirical or theoretical question, not the function name? Use [Choosing a Method](@ref choosing_a_model).
- Upgrading existing `v1.x` scripts? Read [Upgrading to v2.0.0](@ref migration_v2) and [Structural Macro v1 to v2 Migration Cookbook](@ref dsge_migration_v2).

## Eleven-Pillar Architecture

The `src/` codebase is organized into **11 domain pillars** with explicit module boundaries and one cross-pillar naming and dispatch grammar:

| Pillar | Responsibility | Manual Pages |
|---|---|---|
| `core` | Abstract hierarchies, `MacroModelError` exceptions, `ScopedValue` logging, JLD2 v2 serialization, `ReproManifest` v2 provenance, `StatsAPI` conformance, `AbstractInformationStructure` | [Serialization & Reproducibility](@ref serialization_repro), [Diagnostics & Math](@ref diagnostics_math) |
| `math` | Pure-Julia Kalman filter and RTS smoother, Dogleg trust-region root-finder, unified `Optim` facade, quadrature, HAC and long-run variance (`lrvar`, `lrcov`, `varhac`), RI linear algebra | [Diagnostics & Math](@ref diagnostics_math), [ARIMA & State-Space](@ref arima_statespace) |
| `data` | Observation-major containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`), validation (`diagnose`, `fix`), 7 FRED transforms, 13 bundled datasets, `dgp_*` simulators and `true_*` benchmarks | [Data Containers](@ref data_containers), [Datasets & Transforms](@ref datasets_transforms), [Simulation & DGPs](@ref simulation_dgp) |
| `timeseries` | Trend-cycle filters and pure-Julia X-13ARIMA-SEATS, spectral analysis, ARIMA/SARIMA/ARFIMA/state-space/TVP, ARCH/GARCH/SV/GARCH-MIDAS, SETAR/STAR/Markov-switching, ARDL/NARDL/MIDAS/FMOLS-CCR-DOLS, forecast evaluation | [Filters & Seasonal](@ref filters_seasonal), [Spectral Analysis](@ref spectral), [ARIMA & State-Space](@ref arima_statespace), [Volatility Models](@ref volatility), [Nonlinear Time Series](@ref nonlinear_ts), [ARDL, MIDAS & Cointegrating Reg.](@ref ardl_midas_cointreg), [Forecast Evaluation](@ref forecast_evaluation) |
| `multivariate` | VAR, QVAR, BVAR, TVP-VAR, MF-VAR, DSGE-VAR; VECM and Panel VAR; SVARMA; structural and statistical SVAR identification; generic `irf`/`fevd`/`historical_decomposition`/`forecast`/`nowcast`; Local Projections; static/dynamic/spectral/quantile Factors and FAVAR; mixed-frequency Nowcasting; MGARCH | [VAR & BVAR](@ref var_bvar), [VECM & Panel VAR](@ref vecm_pvar), [SVAR Identification](@ref svar_identification), [Statistical Identification](@ref statistical_identification), [Innovation Accounting](@ref innovation_accounting), [Local Projections](@ref local_projections), [Factor Models & FAVAR](@ref factor_favar), [Nowcasting](@ref nowcasting), [Multivariate GARCH](@ref mgarch) |
| `regression` | OLS/WLS/IV/2SLS/SUR/3SLS, quantile, penalized, robust regression; binary/ordered/multinomial/RI discrete choice, Tobit, Heckman, Poisson, NegBin; panel FE/RE/FD/AB/BB/IV/logit/probit; DiD, event-study LP, LP-DiD, HonestDiD, RDD; GMM/SMM; KDE/kernel regression/LOWESS | [Linear, IV & Systems](@ref linear_iv_systems), [Discrete & Limited Dependent](@ref discrete_ldv), [Panel Models](@ref panel_models), [Causal Inference & DiD](@ref causal_inference), [GMM & SMM](@ref gmm_smm), [Nonparametric](@ref nonparametric) |
| `teststat` | Verb-first `test_<name>` suite for unit roots, breaks, bubbles, cointegration, panel unit roots and cointegration, causality, normality, EDF, variance-ratio, LR/LM, ARCH-LM, and regression diagnostics | [Unit Root Tests](@ref unit_root), [Cointegration Tests](@ref cointegration_tests), [Structural Breaks](@ref structural_breaks), [Panel Tests](@ref panel_tests), [Specification & Diagnostics](@ref specification_diagnostics) |
| `structural` | Domain-agnostic `@block`/`@model`/`@agent`/`Economy` DSL with zero-`eval` `TapeKernel` lowering; perturbation, global, constrained, and OccBin solvers; HA (SSJ, Reiter, Krusell–Smith, DCEGM, Winberry), OLG, and continuous-time HJB–KFE; `@observe`/`@priors`/`EstimationProblem` and ABCD invertibility; Rational Inattention; McKay–Wolf, Barnichon–Mesters OPP, and Caravello–McKay–Wolf policy counterfactuals | [Macro DSL & Economy IR](@ref dsl_overview), [Perturbation Solvers](@ref solvers_perturbation), [Global & Constrained Solvers](@ref solvers_global), [Heterogeneous Agents](@ref heterogeneous_agents), [OLG & Continuous Time](@ref olg_continuous_time), [Structural Estimation](@ref structural_estimation), [Rational Inattention](@ref rational_inattention), [Policy Counterfactuals](@ref policy_counterfactuals), [Extending Blocks](@ref extending_blocks), [Structural v1 to v2 Migration](@ref dsge_migration_v2) |
| `io` | `IOData` container; Leontief and Ghosh models, multipliers, linkages, SDA, hypothetical extraction, RAS/GRAS balancing, environmental footprints; MRIO value-added trade accounting; Baqaee–Farhi nonlinear production networks; public MRIO loaders | [Classical & Environmental IO](@ref io_classical_env), [MRIO Trade Accounting](@ref io_mrio), [Baqaee–Farhi Networks](@ref io_baqaee_farhi), [IO Data & Loaders](@ref io_data) |
| `reporting` | Symmetric `report([io], x)` across text, LaTeX, and HTML backends, universal `Tables.jl` sources, `long_table`, `write_csv`, `coef_table`, `StatsAPI.coeftable`, `point_estimate`/`uncertainty_bounds`, and `refs([io], x)` | [Reporting & Tables](@ref reporting_tables) |
| `plotting` | Unified `plot_result` dispatch emitting self-contained interactive HTML and pure-Julia static SVG (`render_svg`), PNG (`render_png`), and PDF (`render_pdf`) via `save_plot` | [Visualization](@ref visualization) |

## Capabilities by Research Domain

### Data Containers, Bundled Benchmarks & Simulators

- **Observation-major containers** (`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`) preserve variable names, dates, frequency, and transformation codes across 2D indexing, `apply_tcode`/`inverse_tcode`, `diagnose`/`fix`, `xtset`, and every estimation routine ([Data Containers](@ref data_containers)).
- **13 built-in datasets** load via `load_example(...)` without downloads, including US federal public-domain subsets of **FRED-MD (`114` monthly series)** and **FRED-QD (`226` quarterly series)**, the Penn World Table (`CC-BY-4.0`), democracy and minimum-wage panels, US monetary-policy shocks, and textbook macro/micro/IO benchmarks ([Datasets & Transforms](@ref datasets_transforms)).
- **Ground-truth simulators** (`dgp_*`) and analytical truth functions (`true_*`) support reproducible Monte Carlo recovery across VAR, SVARMA, ARIMA, VECM, GARCH/SV/MGARCH, factor/FAVAR, LP, panel, DiD, GMM, and DSGE workflows ([Simulation & DGPs](@ref simulation_dgp)).

### Univariate Time Series & Forecast Evaluation

- **Filters and seasonal adjustment**: Hodrick–Prescott (`filter_hp`), Hamilton (`filter_hamilton`), Beveridge–Nelson (`filter_beveridge_nelson`), Baxter–King (`filter_baxter_king`), boosted HP (`filter_boosted_hp`), ideal band-pass (`filter_bandpass`), and pure-Julia X-13ARIMA-SEATS (`filter_x13`) with unified `trend`/`cycle`/`seasonal`/`adjusted` accessors ([Filters & Seasonal](@ref filters_seasonal)).
- **Parametric mean, state-space, volatility & nonlinear models**: ARIMA/SARIMA/ARFIMA and linear-Gaussian state-space/TVP models ([ARIMA & State-Space](@ref arima_statespace)); ARCH, GARCH, EGARCH, GJR-GARCH, IGARCH, CGARCH, APARCH, FIGARCH/FIEGARCH, GARCH-MIDAS, and Gibbs-sampled Stochastic Volatility ([Volatility Models](@ref volatility)); Threshold/SETAR, STAR, and Markov-switching models ([Nonlinear Time Series](@ref nonlinear_ts)); spectral density, cross-spectrum, and portmanteau tests ([Spectral Analysis](@ref spectral)).
- **Mixed-order cointegration, MIDAS & forecast evaluation**: ARDL/NARDL/PMG with bounds testing, MIDAS regressions, single-equation and panel FMOLS/CCR/DOLS ([ARDL, MIDAS & Cointegrating Reg.](@ref ardl_midas_cointreg)); accuracy scores, Diebold–Mariano, Clark–West, Mincer–Zarnowitz, encompassing tests, and forecast combination ([Forecast Evaluation](@ref forecast_evaluation)).

### Multivariate Systems, Identification, Factors & Nowcasting

- **VAR, Bayesian VAR, VECM & Panel VAR**: Frequentist VAR, Quantile VAR, conditional forecasts, Minnesota/GLP/TVP-SV/mixed-frequency BVAR, and Del Negro–Schorfheide DSGE-VAR ([VAR & BVAR](@ref var_bvar)); Johansen/Engle–Granger VECM, SVEC common-trends identification, and Arellano–Bond/Blundell–Bond GMM Panel VAR ([VECM & Panel VAR](@ref vecm_pvar)).
- **Structural & statistical identification**: Economic schemes (Cholesky, sign, Arias sign-and-zero, Uhlig penalty, narrative, long-run, proxy SVAR, AB-model ML, max-share, robust Bayes) ([SVAR Identification](@ref svar_identification)) alongside statistical schemes (ICA, non-Gaussian ML/LMS, higher-moment GMM, Markov-switching/GARCH/smooth-transition/external-volatility, Lewis TVV, Bertsche–Braun SV-SVAR) and causal/non-causal, invertible/non-invertible structural SVARMA ([Statistical Identification](@ref statistical_identification)).
- **Unified post-estimation, Local Projections, Factors, Nowcasting & MGARCH**: Pure generics `irf`, `fevd`, `historical_decomposition`, `forecast`, and `nowcast` ([Innovation Accounting](@ref innovation_accounting)); Jordà, IV, smooth, state-dependent, propensity, doubly robust, and structural Local Projections ([Local Projections](@ref local_projections)); static, dynamic, spectral GDFM/FHLZ/I(1)/TV-GDFM, quantile factor models, FAVAR/QFAVAR, and Growth-at-Risk ([Factor Models & FAVAR](@ref factor_favar)); DFM/BVAR/bridge mixed-frequency nowcasting and news decomposition ([Nowcasting](@ref nowcasting)); CCC, DCC, and BEKK multivariate GARCH ([Multivariate GARCH](@ref mgarch)).

### Regression, Panel, Causal Inference, GMM & Hypothesis Tests

- **Cross-section, panel & causal inference**: OLS/WLS/IV/2SLS/SUR/3SLS, quantile, ridge/lasso/elastic-net, robust M/MM ([Linear, IV & Systems](@ref linear_iv_systems)); binary, ordered, multinomial, and RI discrete choice, Tobit, Heckman, Poisson, and NegBin ([Discrete & Limited Dependent](@ref discrete_ldv)); panel FE/RE/FD/Between/CRE/AB/BB, panel IV, and panel discrete choice ([Panel Models](@ref panel_models)); staggered DiD (TWFE, Callaway–Sant'Anna, Sun–Abraham, BJS, dCDH, event-study LP, LP-DiD, HonestDiD) and RDD ([Causal Inference & DiD](@ref causal_inference)); GMM/SMM ([GMM & SMM](@ref gmm_smm)); KDE, kernel regression, and LOWESS ([Nonparametric](@ref nonparametric)).
- **Verb-first `test_<name>` suite**: Unit roots and explosive bubbles ([Unit Root Tests](@ref unit_root)), system and residual cointegration ([Cointegration Tests](@ref cointegration_tests)), single, multiple, and factor structural breaks ([Structural Breaks](@ref structural_breaks)), first- and second-generation panel tests ([Panel Tests](@ref panel_tests)), and normality, EDF, Granger, LR/LM, ARCH, and regression diagnostics ([Specification & Diagnostics](@ref specification_diagnostics)).

### Structural Macroeconomics, Input-Output & Infrastructure

- **Domain-agnostic equilibrium DSL & solvers**: `@block`, `@model`, `@agent`, and `Economy` compile closure-free IR into zero-`eval` `TapeKernel` bytecode ([Macro DSL & Economy IR](@ref dsl_overview)), serving linear and order 2–3 pruned perturbation ([Perturbation Solvers](@ref solvers_perturbation)), global collocation/PFI/VFI, perfect foresight, and OccBin ([Global & Constrained Solvers](@ref solvers_global)), heterogeneous agents via SSJ/Reiter/Krusell–Smith/DCEGM/Winberry ([Heterogeneous Agents](@ref heterogeneous_agents)), OLG and continuous-time HJB–KFE ([OLG & Continuous Time](@ref olg_continuous_time)), orthogonal `@observe`/`@priors`/`EstimationProblem` estimation and ABCD invertibility ([Structural Estimation](@ref structural_estimation)), Rational Inattention ([Rational Inattention](@ref rational_inattention)), policy counterfactuals and OPP ([Policy Counterfactuals](@ref policy_counterfactuals)), and user-defined blocks ([Extending Blocks](@ref extending_blocks)).
- **Input-Output & production networks**: Leontief/Ghosh classical and environmental footprint accounting ([Classical & Environmental IO](@ref io_classical_env)), MRIO value-added trade decomposition ([MRIO Trade Accounting](@ref io_mrio)), Baqaee–Farhi nonlinear production networks and wedges ([Baqaee–Farhi Networks](@ref io_baqaee_farhi)), and public MRIO downloaders/parsers ([IO Data & Loaders](@ref io_data)).
- **Reporting, graphics, persistence & math**: Symmetric `report`, `StatsAPI.coeftable`, `Tables.jl` sources, `long_table`, and `refs` ([Reporting & Tables](@ref reporting_tables)); native static SVG/PNG/PDF and interactive HTML plots ([Visualization](@ref visualization)); checksummed JLD2 v2 persistence and `ReproManifest` v2 audits ([Serialization & Reproducibility](@ref serialization_repro)); typed `MacroModelError` exceptions, `ScopedValue` logging, and HAC/LRV math kernels ([Diagnostics & Math](@ref diagnostics_math)).

## Core Guarantees & Installation

- **Minimum Julia version**: **Julia `1.13`** or newer (`Base.ScopedValues`, `:greedy` threading with thread-count-invariant `Xoshiro` sub-seeding, `Base.OncePerProcess`, `Base.Lockable`, and Julia `public` contracts).
- **Zero-`[weakdeps]` core guarantee**: Every core econometric, time-series, multivariate, regression, panel, input-output, and structural solver works out of the box with **zero optional weak dependencies installed** (built-in pure-Julia Dogleg trust-region solver, `Optim`, `NLopt`, `MadNLPCore` + `SuiteSparse` UMFPACK).
- **Optional `[weakdeps]` extensions**: `NonlinearSolve`, `JuMP` + `Ipopt`, `JuMP` + `PATHSolver`, `XLSX`, and `ZipFile` live strictly in `[weakdeps]` and activate only when explicitly imported. See [Installation & First Workflow](@ref getting_started).

Install from the Julia General registry:

```julia
using Pkg
Pkg.add("MacroEconometricModels")
```

## Project Reference & License

- [Notation](@ref notation) — canonical mathematical symbols across all manual pages
- [Bibliography](@ref bibliography) — complete academic reference list
- [Changelog](@ref changelog) — version history and breaking changes
- [How to Cite](@ref citation) — citation instructions and `refs(...)` usage
- [API Reference](@ref api_page) — complete exported and `public` API reference across all 11 pillars

**MacroEconometricModels.jl** is released under the [GNU General Public License v3.0 (`GPL-3.0-only`)](https://www.gnu.org/licenses/gpl-3.0.en.html). Display the warranty disclaimer and redistribution terms at the REPL with `warranty()` and `conditions()`. Bundled datasets and vendored assets are documented in `DATA_LICENSES.md` and `THIRD_PARTY_LICENSES.md`.

## Contents

```@contents
Pages = [
    "getting_started.md",
    "choosing_a_model.md",
    "migration_v2.md",
    "data_containers.md",
    "datasets_transforms.md",
    "simulation_dgp.md",
    "filters_seasonal.md",
    "spectral.md",
    "arima_statespace.md",
    "volatility.md",
    "nonlinear_ts.md",
    "ardl_midas_cointreg.md",
    "forecast_evaluation.md",
    "var_bvar.md",
    "vecm_pvar.md",
    "svar_identification.md",
    "statistical_identification.md",
    "innovation_accounting.md",
    "local_projections.md",
    "factor_favar.md",
    "nowcasting.md",
    "mgarch.md",
    "linear_iv_systems.md",
    "discrete_ldv.md",
    "panel_models.md",
    "causal_inference.md",
    "gmm_smm.md",
    "nonparametric.md",
    "unit_root.md",
    "cointegration_tests.md",
    "structural_breaks.md",
    "panel_tests.md",
    "specification_diagnostics.md",
    "dsl_overview.md",
    "solvers_perturbation.md",
    "solvers_global.md",
    "heterogeneous_agents.md",
    "olg_continuous_time.md",
    "structural_estimation.md",
    "rational_inattention.md",
    "policy_counterfactuals.md",
    "extending_blocks.md",
    "dsge_migration_v2.md",
    "io_classical_env.md",
    "io_mrio.md",
    "io_baqaee_farhi.md",
    "io_data.md",
    "reporting_tables.md",
    "visualization.md",
    "serialization_repro.md",
    "diagnostics_math.md",
    "notation.md",
    "bibliography.md",
    "changelog.md",
    "citation.md",
    "api.md",
]
Depth = 2
```

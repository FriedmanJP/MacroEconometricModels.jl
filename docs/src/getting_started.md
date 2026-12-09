# [Installation & First Workflow](@id getting_started)

This guide takes you from a clean Julia installation through a complete empirical macro workflow: loading the bundled US monthly **FRED-MD** panel, transforming series to stationarity, selecting the lag length, estimating a vector autoregression (VAR), tracing identified impulse responses and forecast error variance decompositions, inspecting `StatsAPI.coeftable` and `Tables.jl` outputs, and saving publication-ready plots. Every example runs locally against built-in data with no downloads or API keys.

## Installation & Requirements

**MacroEconometricModels.jl** requires **Julia `1.13` or newer**. Verify your Julia version (`VERSION >= v"1.13"`) and install from the Julia General registry:

```julia
using Pkg
Pkg.add("MacroEconometricModels")
```

From the Julia REPL package mode (`]`):

```text
pkg> add MacroEconometricModels
```

A single `using MacroEconometricModels` brings every estimator, filter, test, structural solver, reporting helper, and plotting method into scope. Initial precompilation runs once per package version; subsequent sessions load in seconds.

### Zero-`[weakdeps]` Core & Optional Extensions

Every core econometric, time-series, multivariate, regression, panel, input-output, and structural solver works out of the box with **zero optional weak dependencies installed**. Specifically:

- Nonlinear root-finding defaults to the built-in pure-Julia Powell Dogleg trust-region solver (with Moré column scaling and OpenBLAS column-pivoted QR Levenberg–Marquardt fallback).
- Unconstrained and box-constrained estimation uses `Optim` and `NLopt`.
- Constrained sparse interior-point nonlinear programs (such as constrained DSGE steady states and transitions with `solver=:madnlp`) use `MadNLPCore` with `SuiteSparse` UMFPACK.

Five optional `[weakdeps]` package extensions activate automatically only when you install and import their trigger package(s) in your own Julia environment:

| Trigger Package(s) | Extension Role | Activation Example |
|---|---|---|
| `NonlinearSolve` | Optional trust-region/Newton steady-state and perfect-foresight backend | `using NonlinearSolve; steady_state(econ; solver=:nonlinearsolve)` |
| `JuMP` + `Ipopt` | Optional interior-point NLP backend for constrained DSGE equilibria | `using JuMP, Ipopt; steady_state(econ; solver=:ipopt)` |
| `JuMP` + `PATHSolver` | Optional mixed-complementarity (MCP) backend for constrained DSGE equilibria | `using JuMP, PATHSolver; steady_state(econ; solver=:path)` |
| `XLSX` | Direct Excel `.xlsx` ingestion for input-output tables | `using XLSX; parse_io("table.xlsx")` |
| `ZipFile` | Direct `.zip` archive parsing for public multi-regional IO tables | `using ZipFile; parse_io("mrio.zip")` |

None of these extensions are required for standard workflows; install an extension only when you explicitly request that backend or file format.

## First Empirical Workflow: Monetary VAR on FRED-MD

We construct a three-variable monthly US monetary VAR [sims1980](@cite) using the built-in **FRED-MD** database (`114` US federal public-domain monthly series, January 2026 vintage [mccracken_ng2016](@cite); the companion quarterly database **FRED-QD** ships with `226` US federal public-domain series).

```@setup gs
using MacroEconometricModels, Random
rng = Xoshiro(42)
```

### Step 1: Load, Transform, and Clean the Panel

`load_example(:fred_md)` returns a `TimeSeriesData` container carrying variable names, monthly frequency, date labels, and official FRED transformation codes. We select industrial production (`INDPRO`), consumer prices (`CPIAUCSL`), and the federal funds rate (`FEDFUNDS`), apply the codebook stationarity transforms with `apply_tcode`, drop leading `NaN` rows introduced by differencing via `fix`, and inspect summary statistics with `describe_data`:

```@example gs
fred = load_example(:fred_md)
raw  = fred[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]]
d    = fix(apply_tcode(raw))
describe_data(d)
```

`apply_tcode` converts `INDPRO` to monthly log differences (output growth), `CPIAUCSL` to second log differences (change in monthly inflation), and `FEDFUNDS` to first differences in percentage points. Metadata travels automatically across 2D slicing, `apply_tcode`, `fix`, and every estimator—no manual matrix extraction is needed. Use `diagnose(raw)` to audit missing, non-finite, or constant columns prior to cleaning, and `inverse_tcode` to map transformed forecasts back to levels ([Data Containers](@ref data_containers), [Datasets & Transforms](@ref datasets_transforms)).

### Step 2: Select Lag Order and Estimate the VAR

Choose the lag length ``p`` by Bayesian Information Criterion (`criterion=:bic`) over candidate orders `1:12`, fit the reduced-form VAR directly on `d`, and display the estimation summary via `report`:

```@example gs
p     = select_lag_order(to_matrix(d), 12; criterion=:bic)
model = estimate_var(d, p)
report(model)
```

BIC selects ``p = 2`` lags across `797` effective monthly observations (always confirm the chosen lag is strictly interior to `max_p`). `report(model)` prints system-wide log-likelihood and information criteria, per-equation fit statistics, seven-column coefficient tables with `68%` macro default confidence intervals (`DEFAULT_CI_MACRO`), residual covariance and correlation matrices, and the companion-matrix stability test. The largest companion eigenvalue modulus is `0.4970 < 1`, confirming stationarity (`is_stationary(model) == true`) so multi-step impulse responses decay smoothly.

### Step 3: Identify Shocks and Compute Impulse Responses

Reduced-form VAR residuals are contemporaneously correlated and lack structural interpretation [lutkepohl2005](@cite). Under recursive Cholesky identification (`method=:cholesky`), placing `FEDFUNDS` last restricts monetary policy shocks to affect industrial production and inflation only after one month while allowing policy to respond contemporaneously to both. We compute 20-month impulse responses with bootstrap intervals (`n_boot=20` for rapid execution here; increase to `500`–`1000` in empirical papers) using our seeded `rng`:

```@example gs
res_irf = irf(model, 20; method=:cholesky, ci_method=:bootstrap, n_boot=20, rng=rng)
report(res_irf)
```

The horizon-``h`` entry of each block gives the response of every variable to a one-standard-deviation structural shock ``h`` months after impact, with stars marking bootstrap intervals excluding zero. The impact response of `FEDFUNDS` to its own shock (`0.4362` percentage points) equals the estimated standard deviation of the monetary innovation. For sign, Arias sign-and-zero, narrative, long-run, proxy, AB-model, or non-Gaussian/heteroskedastic identification, see [SVAR Identification](@ref svar_identification) and [Statistical Identification](@ref statistical_identification).

### Step 4: Forecast Error Variance Decomposition

Decompose each variable's multi-step forecast error variance across the three identified shocks via the pure generic `fevd`:

```@example gs
res_fevd = fevd(model, 20; method=:cholesky)
report(res_fevd)
```

Shares sum to `100%` across every row and horizon. Own shocks account for `97.5%` of industrial production growth variance and `97.8%` of inflation-change variance at 20 months, whereas industrial production shocks explain `6.5%` of federal funds rate forecast variance from horizon 4 onward as policy reacts to real activity. See [Innovation Accounting](@ref innovation_accounting) for historical decompositions and Bayesian credible bands.

### Step 5: Programmatic Access via `StatsAPI` and `Tables.jl`

Every fitted estimator implements `StatsAPI.jl` (`coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `nobs`, `aic`, `bic`, `loglikelihood`). `coeftable(model)` returns a `ModelCoefTable` that prints neatly in the REPL and streams directly into any `Tables.jl` consumer (`DataFrame(coeftable(model))`, `write_csv`):

```@example gs
coeftable(model)
```

For tidy long-format exports of IRFs, FEVDs, historical decompositions, and forecasts, use `long_table(res_irf)` (0-based `0:H-1` horizons for IRFs, 1-based `1:H` for forecasts and FEVDs) and `write_csv`. Display backends switch between `:text`, `:latex`, and `:html` via `set_display_backend` or `with_display_backend`, and academic citations print via `refs(model; format=:bibtex)` ([Reporting & Tables](@ref reporting_tables)).

## Visualization

Pass any fitted model, IRF, FEVD, historical decomposition, forecast, filter, or diagnostic result to `plot_result`. The plotting engine produces self-contained interactive HTML documents alongside native pure-Julia static SVG (`render_svg`), PNG (`render_png`), and PDF (`render_pdf`) files via `save_plot`:

```julia
fig = plot_result(res_irf)
save_plot(fig, "quickstart_irf.svg")   # supports .svg, .png, .pdf, and interactive .html
```

![Quickstart IRF](assets/plots/quickstart_irf.svg)
![Quickstart IRF (dark)](assets/plots/quickstart_irf_dark.svg)

`PlotOutput` renders inline in notebooks and editors and writes completely offline files with zero CDN or external runtime dependencies. See [Visualization](@ref visualization) for panel filtering, horizon/quantile options, and light/dark palettes.

## Saving Results & Verifying Reproducibility

Persist fitted models, result structs, or named bundles in checksummed JLD2 v2 containers with `save_model` and `load_model`, and audit randomized inference bit-for-bit using `ReproManifest` v2 (`seed`, `manifest`, `reproduce`, `export_manifest`, `repro_script`):

```julia
save_model(Dict("var" => model, "irf" => res_irf), "monetary_var.jld2"; note="FRED-MD VAR(2)")
restored = load_model("monetary_var.jld2", "var")

ir_seeded = irf(model, 20; method=:cholesky, ci_method=:bootstrap, n_boot=200, seed=42)
reproduce(ir_seeded, model)   # bit-for-bit verification across thread counts
```

See [Serialization & Reproducibility](@ref serialization_repro) for bundle inspection (`model_info`, `list_bundle_keys`) and manifest diffs (`diff_manifests`).

## The Four-Stage Package Pattern

Every workflow across the 11 pillars follows the same four stages:

| Stage | Representative Functions | Manual Pages |
|---|---|---|
| Load & inspect | `load_example`, `TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`, `describe_data`, `diagnose` | [Data Containers](@ref data_containers), [Datasets & Transforms](@ref datasets_transforms) |
| Transform & test | `apply_tcode`, `fix`, `filter_hp`, `filter_x13`, `unit_root_summary`, `test_adf`, `test_johansen` | [Filters & Seasonal](@ref filters_seasonal), [Unit Root Tests](@ref unit_root) |
| Estimate or solve | `estimate_var`, `estimate_bvar`, `estimate_lp`, `estimate_panel_reg`, `estimate_did`, `@model` + `solve`, `leontief` | [Choosing a Method](@ref choosing_a_model) |
| Analyze, report & persist | `irf`, `fevd`, `historical_decomposition`, `forecast`, `report`, `coeftable`, `plot_result`, `save_model`, `reproduce` | [Innovation Accounting](@ref innovation_accounting), [Reporting & Tables](@ref reporting_tables), [Serialization & Reproducibility](@ref serialization_repro) |

## Common Pitfalls

1. **Julia version below `1.13`.** Check `VERSION` before installing; older Julia releases fail dependency resolution against `[compat] julia = "1.13"`.
2. **Transposed matrices.** All matrix inputs are observation-major (``T \times n``: rows are periods or observations, columns are variables). Passing typed containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`) prevents orientation bugs.
3. **Fitting stationary models on raw levels.** Raw FRED-MD and FRED-QD levels contain unit roots and deterministic trends. Transform via `apply_tcode` (or screen with `unit_root_summary`) before fitting a stationary VAR, or adopt a cointegrated specification ([VECM & Panel VAR](@ref vecm_pvar)).
4. **Unrepaired leading `NaN`s after differencing.** Estimators reject non-finite inputs with `DataValidationError`. Call `fix(d)` for listwise deletion or `fix(d; method=:interpolate)` for interior missing values.
5. **Cholesky ordering sensitivity.** Recursive identification depends on variable order. Order slower-moving macroeconomic variables before fast-moving financial or policy instruments, and cross-check against sign, narrative, proxy, or statistical identification ([SVAR Identification](@ref svar_identification)).
6. **Unseeded stochastic inference.** Always pass `seed=42` (or `rng = Xoshiro(42)`) to bootstrap, MCMC, SMC, and simulation routines so results attach a verifiable `ReproManifest` and reproduce identically across thread counts.

## References

- [lutkepohl2005](@cite)
- [mccracken_ng2016](@cite)
- [sims1980](@cite)

**See also**: [Choosing a Method](@ref choosing_a_model), [Upgrading to v2.0.0](@ref migration_v2), [Data Containers](@ref data_containers), [Datasets & Transforms](@ref datasets_transforms), [VAR & BVAR](@ref var_bvar), [SVAR Identification](@ref svar_identification), [Innovation Accounting](@ref innovation_accounting), [Reporting & Tables](@ref reporting_tables), [Visualization](@ref visualization), [Serialization & Reproducibility](@ref serialization_repro).

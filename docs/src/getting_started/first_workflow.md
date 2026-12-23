# [First Empirical Workflow](@id first_workflow)

This walkthrough executes a complete empirical macroeconomic study using built-in US monthly **FRED-MD** data: loading a typed container, applying stationarity transformations, selecting the lag order, estimating a monetary vector autoregression (VAR), tracing identified impulse responses and forecast error variance decompositions, inspecting `StatsAPI.coeftable` outputs, and saving publication figures and checksummed archives. Every block runs locally with zero downloads or external credentials.

## Data Preparation

We construct a three-variable monthly US monetary VAR following [sims1980](@citet) using the bundled **FRED-MD** database (`114` US federal public-domain monthly series, January 2026 vintage [mccracken_ng2016](@cite)). Calling `load_example(:fred_md)` returns a [`TimeSeriesData`](@ref) container carrying variable names, monthly frequency, and official transformation codes.

We slice industrial production (`INDPRO`), consumer prices (`CPIAUCSL`), and the federal funds rate (`FEDFUNDS`), extract the longest contiguous hole-free balanced subperiod with `extract_balanced`, apply each series' codebook transformation via `apply_tcode`, and display the resulting summary table with `report(describe_data(d))`:

```@example first_wf
using MacroEconometricModels, Random
fred = load_example(:fred_md)
raw  = extract_balanced(fred[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]])
d    = apply_tcode(raw)
report(describe_data(d))
```

`apply_tcode` converts `INDPRO` to monthly log differences (output growth), `CPIAUCSL` to second log differences (change in monthly inflation), and `FEDFUNDS` to first differences in percentage points. Metadata travels automatically through 2D slicing, `extract_balanced`, `apply_tcode`, and model estimators such as `estimate_var` (matrix-only utilities such as `select_lag_order` accept `to_matrix(d)`). Use `diagnose(raw)` to audit missing, non-finite, or constant columns before cleaning, and `inverse_tcode` to map transformed forecasts back to original levels (see [Time Series Containers](@ref time_series_data) and [Stationarity Transformations](@ref stationarity_transforms)).

## Lag Selection

Select the lag length ``p`` via the Bayesian Information Criterion (`criterion=:bic`) across candidate orders `1:12` (passing the underlying numeric matrix via `to_matrix(d)`), estimate the reduced-form VAR directly on the typed container `d`, and display the estimation summary with `report(model)`:

```@example first_wf
p     = select_lag_order(to_matrix(d), 12; criterion=:bic)
model = estimate_var(d, p)
report(model)
```

BIC selects ``p = 2`` lags across the stationary monthly sample, strictly interior to `max_p = 12`. The `report(model)` table prints system-wide log-likelihood and information criteria, equation-by-equation fit diagnostics, seven-column coefficient estimates with `68%` macro default confidence intervals (`DEFAULT_CI_MACRO`), residual covariance and correlation matrices, and companion-matrix stability roots. All companion eigenvalues lie strictly inside the unit circle (`is_stationary(model) == true`), ensuring multi-step impulse responses decay smoothly.

## Structural Impulse Responses

Reduced-form VAR residuals exhibit contemporaneous cross-equation correlation and do not represent primitive policy innovations [lutkepohl2005](@cite). Under recursive Cholesky identification (`method=:cholesky`), ordering `FEDFUNDS` last restricts monetary policy shocks to affect industrial production and inflation with a one-month lag while allowing the policy rate to react contemporaneously to output and price surprises.

We compute 20-month impulse responses with residual bootstrap intervals (`n_boot=200`) using our seeded `rng`:

```@example first_wf
rng     = Xoshiro(42)
res_irf = irf(model, 20; method=:cholesky, ci_method=:bootstrap, n_boot=200, rng=rng)
report(res_irf)
```

Each horizon-``h`` entry records the response of every variable ``h`` months after a one-standard-deviation structural shock, with stars marking intervals excluding zero. The impact response of `FEDFUNDS` to its own innovation equals the estimated standard deviation of the monetary policy shock. For sign, Arias sign-and-zero, narrative, long-run, proxy, AB-model, or statistical identification, see [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Sign-Restricted SVAR](@ref svar_sign_restrictions), [Proxy SVAR](@ref svar_proxy), and [Non-Gaussian SVAR](@ref svar_nongaussian).

## Variance Decomposition

Decompose each variable's multi-step forecast error variance across the three recursive shocks via the pure generic `fevd`:

```@example first_wf
res_fevd = fevd(model, 20; method=:cholesky)
report(res_fevd)
```

Variance shares sum to `100%` across every row and horizon. Own shocks account for the overwhelming share of short-run industrial production growth and inflation-change variance, while industrial production innovations explain an expanding share of federal funds rate forecast variance at horizons beyond one quarter as monetary policy responds to real activity. See [Impulse Response Analysis](@ref impulse_responses), [Forecast Error Variance Decomposition](@ref variance_decomposition), and [Historical Shock Decomposition](@ref historical_decomposition).

## Tabular Extraction

Every fitted model conforms to `StatsAPI.jl` (`coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `nobs`, `aic`, `bic`, `loglikelihood`). Calling `coeftable(model)` returns a `ModelCoefTable` that prints via `report(coeftable(model))` and streams directly into any `Tables.jl` sink such as `DataFrame(coeftable(model))` or `write_csv`:

```@example first_wf
report(coeftable(model))
```

For tidy long-format exports of IRFs, FEVDs, historical decompositions, and forecasts, use `long_table(res_irf)` (0-based `0:H-1` horizons for IRFs; 1-based `1:H` horizons for forecasts and FEVDs) and `write_csv`. Display formats switch between `:text`, `:latex`, and `:html` via `set_display_backend` or `with_display_backend`, and AEA method citations print via `refs(model)` (see [Formatted Estimation Tables](@ref estimation_reporting), [Result Table Extraction](@ref tidy_result_tables), and [Runtime Method Citations](@ref runtime_citations)).

## Figure Export

Pass any fitted model, IRF, FEVD, historical decomposition, forecast, filter, or diagnostic result to `plot_result`. The pure-Julia `PX` graphics engine produces offline interactive HTML alongside static SVG (`render_svg`), PNG (`render_png`), and PDF (`render_pdf`) files via `save_plot`:

```@example first_wf
fig = plot_result(res_irf)
mktempdir() do dir
    save_plot(fig, joinpath(dir, "quickstart_irf.svg"))  # supports .svg, .png, .pdf, .html
end
report(res_irf)
```

![Quickstart monetary VAR impulse responses](../assets/plots/quickstart_irf.svg)
![Quickstart monetary VAR impulse responses (dark)](../assets/plots/quickstart_irf_dark.svg)

See [Unified Result Plotting](@ref interactive_plotting) and [Publication Figure Export](@ref publication_figure_export) for layout filtering, quantile bands, and theme options.

## Reproducible Archives

Persist fitted models, analysis results, or named dictionaries in checksummed JLD2 v2 archives with `save_model` and `load_model`, and audit stochastic inference bit-for-bit via `ReproManifest` v2 (`seed`, `manifest`, `reproduce`, `export_manifest`, `repro_script`):

```@example first_wf
ir_seeded = irf(model, 20; method=:cholesky, ci_method=:bootstrap, n_boot=200, seed=42)
rep = mktempdir() do dir
    path = joinpath(dir, "monetary_var.jld2")
    save_model(Dict("var" => model, "irf" => ir_seeded), path; note="FRED-MD VAR(2)")
    restored = load_model(path, "var")
    reproduce(ir_seeded, restored)   # bit-for-bit verification across thread counts
end
report(rep)
```

See [Model Serialization](@ref model_serialization) and [Reproducibility Provenance](@ref reproducibility_provenance) for bundle inspection and manifest auditing.

## Package Workflow Pattern

Every empirical and structural workflow across all 11 pillars follows the same four stages:

| Stage | Representative Entry Points | Starting Manual Pages |
|---|---|---|
| Load and inspect | `load_example`, `TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`, `describe_data`, `diagnose` | [Time Series Containers](@ref time_series_data), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets) |
| Transform and screen | `apply_tcode`, `fix`, `dropna`, `filter_hp`, `filter_x13`, `unit_root_summary`, `test_adf`, `test_johansen` | [Stationarity Transformations](@ref stationarity_transforms), [Classical Unit Root Tests](@ref classical_unit_root) |
| Estimate or solve | `estimate_var`, `estimate_bvar`, `estimate_lp`, `estimate_panel_reg`, `estimate_did`, `@model`, `solve`, `leontief` | [Method Selection Guide](@ref choosing_a_model) |
| Analyze and persist | `irf`, `fevd`, `historical_decomposition`, `forecast`, `report`, `coeftable`, `plot_result`, `save_model`, `reproduce` | [Impulse Response Analysis](@ref impulse_responses), [Formatted Estimation Tables](@ref estimation_reporting), [Model Serialization](@ref model_serialization) |

## Common Pitfalls

1. **Transposed matrices**: All matrix inputs are observation-major (``T \times n``: rows are periods or entities, columns are variables). Passing typed containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`) prevents orientation errors.
2. **Stationary models on raw levels**: Raw FRED-MD and FRED-QD levels contain stochastic trends. Apply `apply_tcode` or screen with `unit_root_summary` before fitting stationary VARs, or estimate a cointegrated specification ([Vector Error Correction Models](@ref vecm)).
3. **Unrepaired `NaN` entries**: Estimators reject non-finite entries with `DataValidationError`. Call `dropna(d)` or `fix(d; method=:listwise)` for deletion, `fix(d; method=:interpolate)` for interior gaps, or `balance_series(d)` for DFM smoothing.
4. **Recursive ordering sensitivity**: Cholesky identification depends on variable order. Place slow-moving real activity and prices ahead of fast financial or policy rates, and cross-check against sign, narrative, proxy, or statistical identification.
5. **Unseeded stochastic inference**: Pass `seed=42` (or `rng = Xoshiro(42)`) to bootstrap, MCMC, SMC, and simulation routines so results attach a verifiable `ReproManifest`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Installation](@ref installation), [Method Selection Guide](@ref choosing_a_model), [Release v2.0.0 Migration Guide](@ref migration_v2), [Time Series Containers](@ref time_series_data), [Stationarity Transformations](@ref stationarity_transforms), [Reduced-Form Vector Autoregression](@ref var), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Impulse Response Analysis](@ref impulse_responses), [Formatted Estimation Tables](@ref estimation_reporting).

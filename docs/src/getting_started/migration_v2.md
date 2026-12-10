# [Release v2.0.0 Migration Guide](@id migration_v2)

`MacroEconometricModels.jl` `v2.0.0` consolidates the entire package onto one **11-pillar architecture**, a **100% verb-first API grammar**, pure multiple-dispatch post-estimation generics, one canonical cross-pillar keyword vocabulary, universal `StatsAPI.jl` and `Tables.jl` conformance, JLD2 `v2` checksummed persistence, and `ReproManifest` `v2` provenance.

For the structural macroeconomics DSL overhaul (`@dsge` to `@model`/`@block`/`@agent`, `E[...]` to `𝔼[...]`, `@optimize`, `@constraints`, `Presets.*`, `dynare_prior` to `BetaMS`/`GammaMS`/`NormalMS`/`InvGamma1MS`/`InvGamma2MS`, and `@observe`/`@priors`/`EstimationProblem`), follow the companion [Structural v2.0.0 Migration Cookbook](@ref dsge_migration_v2).

## Breaking Changes Summary

| Area | `v1.x` Behavior | `v2.0.0` Replacement |
|---|---|---|
| Minimum Julia runtime | Julia `1.10` | **Julia `1.13`** (`Base.ScopedValues`, `:greedy` threading, `OncePerProcess`, `Lockable`, `public`) |
| `src/` organization | 39 flat top-level directories | **11 domain pillars**: `core`, `math`, `data`, `timeseries`, `multivariate`, `regression`, `teststat`, `structural`, `io`, `reporting`, `plotting` |
| Solver dependencies | `NonlinearSolve` and `JuMP` in `[deps]` | **Zero-`[weakdeps]` core guarantee**; `NonlinearSolve`, `JuMP`+`Ipopt`, `JuMP`+`PATHSolver`, `XLSX`, `ZipFile` are optional `[weakdeps]` extensions |
| Action function names | Mixed suffixes (`*_test`, `*_filter`, `estimate_xt*`, bare names) | 100% verb-first: `test_<name>`, `filter_<name>`, `estimate_panel_*`, `estimate_negbin`, `io_<name>`, `dgp_<name>` |
| Post-estimation calls | Model-prefixed (`lp_irf`, `pvar_irf`, `qirf`, `favar_panel_irf`, `nowcast_gdfm`) | Pure generics: `irf`, `fevd`, `historical_decomposition`, `forecast`, `nowcast`, `steady_state`, `transition` |
| Keywords and enums | Mixed (`reps`, `maxiter`, `vcov_type`, `se`, `ci_type`, `:C`, `:ADF`, `:I`) | Canonical vocabulary (`n_draws`/`n_boot`/`n_sim`/`n_particles`, `max_iter`, `cov_type`, `ci_method`, lowercase `snake_case` enums) |
| Persistence and provenance | Format `v1` containers; partial manifest metadata | JLD2 `v2` (`SERIALIZATION_FORMAT_VERSION == 2`) with SHA-256 checksums and `ReproManifest` `v2` |
| Bundled FRED datasets | Mixed public and commercial series | US federal public-domain subsets only: **FRED-MD (`114` series)** and **FRED-QD (`226` series)** |

## Runtime Architecture

### Julia Runtime Floor

- Upgrade to **Julia `1.13`** or newer (`[compat] julia = "1.13"`).
- The package is licensed strictly under **`GPL-3.0-only`** (`warranty()`, `conditions()`). Core `[deps]` contain zero GPL-incompatible solver binaries; constrained DSGE NLP support uses modular `MadNLPCore` + `SuiteSparse` UMFPACK.

### Source Directory Reorganization

Scripts that import exported symbols via `using MacroEconometricModels` are unaffected by internal file moves, while contributors and extensions referencing `src/` paths should note the 11-pillar layout:

| `v2.0.0` Pillar | Consolidated `v1.x` Modules |
|---|---|
| `src/core/` | `core/` (exceptions, logging, serialization v2, reproducibility v2, `StatsAPI`, `AbstractInformationStructure`) |
| `src/math/` | Kalman kernels, quadrature, pure-Julia Dogleg root-finder, unified `Optim` facade, RI algebra |
| `src/data/` | `data/` containers, transforms, examples, plus public `data/dgp/` simulators |
| `src/timeseries/` | `filters/`, `x13/`, `spectral/`, `arima/`, `statespace/`, `volatility/` (`arch`/`garch`/`sv`), `nonlinear/`, `ardl/`, `midas/`, `cointreg/`, `fceval/` |
| `src/multivariate/` | `var/`, `bvar/`, `vecm/`, `pvar/`, `svar/`, `svarma/`, `nongaussian/`, `innovation/`, `lp/`, `factor/`, `favar/`, `nowcast/` |
| `src/regression/` | `linear/`, `ldv/`, `systems/`, `panel/` (`preg/`), `causal/` (`did/`), `gmm/`, `nonparametric/` |
| `src/teststat/` | `unitroot/`, `cointegration/`, `breaks/`, `panel/`, `specification/` |
| `src/structural/` | `dsl/`, `dsge/`, `olg/`, `ct/`, `ri/`, `counterfactual/`, `estimation/`, `abcd/`, `presets/` |
| `src/io/` | `io/` classical, environmental, MRIO, Baqaee–Farhi, `io/download/` |
| `src/reporting/` | `display.jl`, `summary*.jl`, `tables_core.jl`, `tables_ts.jl`, `tables_reg.jl`, `tables_v2.jl` |
| `src/plotting/` | Pure-Julia scene IR, static SVG/PNG/PDF engine, interactive HTML renderers, domain dispatches |

### Optional Extensions

All core econometric and structural solvers run out of the box with zero optional packages installed. When explicitly requesting an optional solver or archive format, install and import the matching extension package:

```julia
# Optional nonlinear root-finder backend
using NonlinearSolve
ss = steady_state(econ; solver=:nonlinearsolve)

# Optional JuMP + Ipopt or PATHSolver backends
using JuMP, Ipopt
ss = steady_state(econ; solver=:ipopt)

# Optional Excel or zipped MRIO ingestion
using XLSX, ZipFile
io_tbl = parse_io("regional_table.xlsx")
```

## Verb-First Function Renames

Every action verb now follows one prefix convention (`estimate_*`, `identify_*`, `select_*`, `test_*`, `filter_*`, `dgp_*`, `true_*`, `io_*`, `download_*`, `parse_*`).

### Hypothesis Test Renames

| Domain | Retired `v1.x` Name(s) | `v2.0.0` Name(s) |
|---|---|---|
| Core unit root | `adf_test`, `kpss_test`, `pp_test`, `za_test`, `ng_perron_test` | `test_adf`, `test_kpss`, `test_pp`, `test_za`, `test_ng_perron` |
| Extended unit root | `dfgls_test`, `ers_test`, `fourier_adf_test`, `fourier_kpss_test`, `lm_unitroot_test`, `adf_2break_test`, `hegy_test`, `sadf_test`, `gsadf_test` | `test_dfgls`, `test_ers`, `test_fourier_adf`, `test_fourier_kpss`, `test_lm_unitroot`, `test_adf_2break`, `test_hegy`, `test_sadf`, `test_gsadf` |
| Cointegration | `johansen_test`, `engle_granger_test`, `phillips_ouliaris_test`, `gregory_hansen_test`, `hansen_instability_test`, `park_added_test` | `test_johansen`, `test_engle_granger`, `test_phillips_ouliaris`, `test_gregory_hansen`, `test_hansen_instability`, `test_park_added` |
| Breaks and panels | `andrews_test`, `bai_perron_test`, `factor_break_test`, `panic_test`, `pesaran_cips_test`, `moon_perron_test`, `ips_test`, `llc_test`, `pedroni_test`, `dh_causality_test` | `test_andrews`, `test_bai_perron`, `test_factor_break`, `test_panic`, `test_pesaran_cips`, `test_moon_perron`, `test_ips`, `test_llc`, `test_pedroni`, `test_dh_causality` |
| Time-series tests | `ljung_box_test`, `box_pierce_test`, `durbin_watson_test`, `arch_lm_test`, `bds_test`, `bounds_test`, `gph_test`, `diebold_mariano`, `clark_west`, `mincer_zarnowitz`, `granger_test` | `test_ljung_box`, `test_box_pierce`, `test_durbin_watson`, `test_arch_lm`, `test_bds`, `test_bounds`, `test_gph`, `test_diebold_mariano`, `test_clark_west`, `test_mincer_zarnowitz`, `test_granger` |
| Regression diagnostics | `white_test`, `breusch_pagan_test`, `reset_test`, `chow_test`, `cusum_test`, `hausman_test`, `hausman_iia`, `brant_test`, `dispersion_test`, `j_test`, `normality_test_suite`, `coibion_gorodnichenko_test` | `test_white`, `test_breusch_pagan` / `test_breusch_pagan_lm`, `test_reset`, `test_chow`, `test_cusum`, `test_hausman`, `test_hausman_iia`, `test_brant`, `test_dispersion`, `test_hansen_j`, `normality_summary`, `test_coibion_gorodnichenko` |

### Estimator Renames

| Pillar | Retired `v1.x` Name(s) | `v2.0.0` Name(s) |
|---|---|---|
| Time-series filters | `hp_filter`, `hamilton_filter`, `beveridge_nelson`, `baxter_king`, `boosted_hp`, `x13_filter`, `ideal_bandpass` | `filter_hp`, `filter_hamilton`, `filter_beveridge_nelson`, `filter_baxter_king`, `filter_boosted_hp`, `filter_x13`, `filter_bandpass` |
| Panel regression | `estimate_xtreg`, `estimate_xtiv`, `estimate_xtlogit`, `estimate_xtprobit`, `estimate_xtcointreg`, `estimate_nbreg` | `estimate_panel_reg`, `estimate_panel_iv`, `estimate_panel_logit`, `estimate_panel_probit`, `estimate_panel_cointreg`, `estimate_negbin` |
| Causal and nonparametric | `estimate_event_study_lp`, `estimate_lp_did`, `kernel_density`, `kernel_reg`, `lowess` | `estimate_did_event_study`, `estimate_did_lp`, `estimate_kde`, `estimate_kernel_reg`, `estimate_lowess` |
| State-space and nowcasting | `local_level`, `local_linear_trend`, `estimate_ssvarma`, `nowcast_dfm`, `nowcast_bvar`, `nowcast_bridge` | `estimate_local_level`, `estimate_local_linear_trend`, `estimate_svarma`, `estimate_nowcast_dfm`, `estimate_nowcast_bvar`, `estimate_nowcast_bridge` |
| Order selection | `ic_criteria`, `pvar_lag_selection`, `gmm_moment_selection` | `select_factors`, `select_pvar_lags`, `select_gmm_moments` |
| Long-run variance | `long_run_variance`, `long_run_covariance` (`bandwidth=0` auto) | `lrvar`, `lrcov` (`bandwidth=:andrews` auto; `0` means literal zero lag) |
| Input-output verbs | `multipliers`, `linkages`, `footprint`, `impact`, `balance`, `aggregate`, `price_model`, `network_stats` (`type=:I/:II`) | `io_multipliers`, `io_linkages`, `io_footprint`, `io_impact`, `io_balance`, `io_aggregate`, `io_price_model`, `io_network_stats` (`closed::Bool=false`) |
| Simulators | Ad-hoc simulation utilities | Standardized `dgp_<name>(rng; T, burn, ...)` and `true_<name>(...)` |

## Pure Generic Post-Estimation Dispatch

Model-prefixed post-estimation wrappers are replaced by pure multiple-dispatch generics:

| Generic Verb | Retired `v1.x` Wrappers | `v2.0.0` Call Pattern |
|---|---|---|
| `irf` | `lp_irf`, `lp_iv_irf`, `smooth_lp_irf`, `state_irf`, `propensity_irf`, `pvar_irf`, `pvar_oirf`, `pvar_girf`, `pvar_bootstrap_irf`, `qirf`, `favar_panel_irf`, `sdfm_panel_irf`, `qfavar_panel_irf` | `irf(model, H; method=:oirf \| :girf, space=:panel \| :factor, ...)` |
| `fevd` | `lp_fevd`, `pvar_fevd`, `pvar_fevd_result`, `spectral_fevd` | `fevd(model, H; view=:spectral, ...)` |
| `forecast` | `favar_panel_forecast`, `qfavar_panel_forecast` | `forecast(model, H; space=:panel \| :factor, ...)` |
| `nowcast` | `nowcast_gdfm` | `nowcast(model, X; ...)` across `NowcastDFM`, `NowcastBVAR`, `NowcastBridge`, and `GeneralizedDynamicFactorModel` |
| `steady_state`, `transition` | `compute_steady_state`, `ct_steady_state`, `lifecycle_steady_state`, `ct_mit_shock`, `lifecycle_transition` | `steady_state(econ)` and `transition(econ, shock_path; ss=ss)` |

**Before (`v1.x`)**:

```julia
ir_lp    = lp_irf(lp_fit)
ir_pvar  = pvar_oirf(pvar_fit, 12)
ir_favar = favar_panel_irf(favar_fit, 20)
nc       = nowcast_gdfm(gdfm_fit, X_ragged)
```

**After (`v2.0.0`)**:

```julia
ir_lp    = irf(lp_fit)
ir_pvar  = irf(pvar_fit, 12; method=:oirf)
ir_favar = irf(favar_fit, 20; space=:panel)
nc       = nowcast(gdfm_fit, X_ragged)
```

## Canonical Cross-Pillar Keywords

Every exported function enforces one canonical keyword vocabulary, validates `Symbol` tokens strictly (throwing `ArgumentError` on unknown values), and requires lowercase `snake_case` `Symbol` enums (retiring uppercase `:C`, `:CT`, `:ADF`, `:BIC`, `:I`, `:II` and collapsed spellings such as `:twostep` or `:mh`):

| Concept | Retired `v1.x` Keyword(s) | Canonical `v2.0.0` Keyword(s) | Notes |
|---|---|---|---|
| Hypothesis significance | `level` (tests/plots), `sig_p` | `alpha` | Default `0.05`; `level` is reserved strictly for `StatsAPI.confint` and `StatsAPI.coeftable` |
| CI or credible coverage | `ci_level`, `ci` | `conf_level` | Defaults: `DEFAULT_CI_MACRO` (`0.68`) and `DEFAULT_CI_MICRO` (`0.90`) |
| Covariance estimator | `vcov_type`, `se` | `cov_type` | Single cross-estimator covariance registry |
| Horizon and lags | `nperiods`, `T_periods`, `T_path`, `adflag` | `horizon`, `n_periods`, `lags` | Consistent across filters, spectral, tests, IRFs, and solvers |
| Replication counts | `reps`, `nreps`, `n_samples`, `mc_reps`, `n_smc` | `n_draws`, `n_boot`, `n_sim`, `n_particles` | Posterior/MCMC (`n_draws`), bootstrap (`n_boot`), Monte Carlo (`n_sim`), particle filter (`n_particles`) |
| Burn-in and caps | `n_burn`, `T_burn`, `maxiter`, `iterations` | `burnin` (MCMC/sim), `burn` (DGP), `max_iter` | Uniform across all iterative solvers and samplers |
| Numerical tolerances | Concrete `::T` tol keywords | `tol::Real`, `abstol::Real`, `reltol::Real` | Defaults resolved via `default_abstol(T)` and `default_reltol(T)` |
| Reproducibility | Global RNG mutation | `rng::AbstractRNG`, `seed::Union{Integer,Nothing}` | Thread-count-invariant per-item `Xoshiro` sub-seeding |
| Deterministic terms | `regression`, `deterministic`, `det_trend`, `trend::Bool` | `trend::Symbol` | Lowercase tokens (`:none`, `:constant`, `:trend`, `:both`, `:const_seas`) |
| CI method | `ci_type`, `quantile_levels`, `qs` | `ci_method`, `quantiles` | `:none`, `:analytical`, `:bootstrap`, `:theoretical`, `:credible`, `:simulation` |
| Shock and damping | `shock_idx`, `shock_index`, `magnitude`, `dampen`, `relax`, `quiet`, `point_estimate` kwarg | `shock`, `shock_size`, `damping`, `central`, `verbose` | Lowercase enums (`:two_step`, `:rwmh`, `:bic`, `:adf`, `:pxp`, `:ixi`) |

Boolean predicates (`is_stationary`, `is_invertible`, `is_determined`, `is_stable`, `is_square`) return strict `Bool`; call `stationarity_summary(var_model)` when you need the companion-eigenvalue diagnostic struct.

## Tabular Interoperability Updates

- **Universal `StatsAPI.jl`**: Fitted models implement `coef`, `vcov`, `stderror`, `confint`, `coeftable`, `residuals`, `fitted`, `predict`, `nobs`, `dof`, `aic`, `bic`, `loglikelihood`, `isfitted`, and `StatsAPI.fit`. `coeftable(m)` returns a `ModelCoefTable` that prints cleanly and satisfies `Tables.istable` (`DataFrame(coeftable(m))`).
- **First-class `Tables.jl` sources**: Data containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`) and analysis results (`ImpulseResponse`, `FEVD`, `HistoricalDecomposition`, forecasts, filters, tests) implement `Tables.istable`, `Tables.schema`, `Tables.columns`, and `Tables.rows`.
- **Standardized `long_table` and `report`**: `long_table` uses 0-based `0:H-1` horizons for IRFs, 1-based `1:H` horizons for forecasts and FEVDs, and column name `time` uniformly, paired with `write_csv`. Both `report(x; ...)` and `report(io::IO, x; ...)` share identical keyword signatures and return `nothing`.

## Persistence Upgrades

- **JLD2 v2 persistence (`SERIALIZATION_FORMAT_VERSION == 2`)**: `save_model(obj, path; note, compress)` and `load_model(path; verify_integrity=true)` store plain-value JLD2 containers tagged with canonical SHA-256 payload checksums, support multi-object bundles (`save_model(Dict("m" => m, "ir" => ir), path)`, `list_bundle_keys`, `model_info`), and throw typed `SerializationError` on format-version mismatch. Artifacts written under `v1.x` (`format_version == 1`) must be re-saved under `v2.0.0`.
- **`ReproManifest` v2**: Records `seed`, `rng_type`, `n_threads`, `blas_config`, `blas_threads`, `julia_version`, `package_version`, `dependency_versions`, `os`, `machine`, `timestamp`, `git_sha`, `git_dirty`, `data_sha256`, `spec_sha256`, and primitive call `settings`. Inspect and verify with `manifest`, `has_manifest`, `export_manifest`, `diff_manifests`, `repro_script`, and `reproduce`.
- **Scoped logging**: `get_log_level()`, `set_log_level(level)`, and `with_log_level(f, level)` use `Base.ScopedValues` without mutating `Logging.global_logger()`.

```julia
save_model(Dict("var" => m, "irf" => ir), "results_v2.jld2"; note="v2 archive")
keys_saved = list_bundle_keys("results_v2.jld2")
m_restored = load_model("results_v2.jld2", "var")
check      = reproduce(ir, m)   # ReproReport verifying bit-for-bit match
```

## Verification Workflow

Run this self-contained empirical check on quarterly US FRED-QD data to confirm verb-first naming (`filter_hp`, `test_adf`, `estimate_var`), pure generic `irf` with `n_boot` and `seed`, `StatsAPI.coeftable`, and `ReproManifest` v2 capture:

```@setup migv2
using MacroEconometricModels, Random
rng = Xoshiro(2026)
```

```@example migv2
qd  = load_example(:fred_qd)
raw = dropna(qd[:, ["GDPC1", "GDPCTPI", "FEDFUNDS"]])
d   = apply_tcode(raw)
hp  = filter_hp(log.(to_vector(raw, :GDPC1)); lambda=1600.0)
adf = test_adf(to_vector(d, :GDPC1); trend=:constant)
report(adf)
```

```@example migv2
m  = estimate_var(d, 2)
ir = irf(m, 12; method=:cholesky, ci_method=:bootstrap, n_boot=50, seed=2026)
report(ir)
```

```@example migv2
report(manifest(ir))
```

## See Also

- [Structural v2.0.0 Migration Cookbook](@ref dsge_migration_v2) — side-by-side migration recipes for `@model`, `@block`, `@agent`, `𝔼[...]`, `@optimize`, `@constraints`, `@observe`, `@priors`, and `Presets`
- [Installation](@ref installation) and [First Empirical Workflow](@ref first_workflow) — fresh `v2.0.0` onboarding tutorial on FRED-MD
- [Method Selection Guide](@ref choosing_a_model) — decision-table routing across all 11 pillars
- [Model Serialization](@ref model_serialization) and [Reproducibility Provenance](@ref reproducibility_provenance) — JLD2 v2 bundles, checksums, and `ReproManifest` v2
- [Formatted Estimation Tables](@ref estimation_reporting) and [Result Table Extraction](@ref tidy_result_tables) — `StatsAPI.coeftable`, `Tables.jl`, `long_table`, and display backends
- [Error Taxonomy](@ref error_diagnostics) and [Linear Algebra Kernels](@ref linear_kalman_kernels) — `MacroModelError` hierarchy, scoped logging, and HAC/LRV kernels
- [Changelog](@ref changelog) — full release history

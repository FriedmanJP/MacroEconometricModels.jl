# MacroEconometricModels.jl v2.0.0 API Constitution (`apirule.md`)

This guide establishes the package-wide API constitution for `MacroEconometricModels.jl` `v2.0.0` across all **11 pillars** (`core`, `math`, `data`, `timeseries`, `multivariate`, `regression`, `teststat`, `structural`, `io`, `reporting`, `plotting`). It sits alongside `docs/docrule.md` (documentation), `docs/plotrule.md` (graphics), and `docs/diagnosticrule.md` (errors, warnings, and logging), and is enforced automatically in CI by `test/harness/api_lint.jl`.

Baseline surface (post-`INFRA-05` / `#1012`): **1,531** exports (**946** functions, **570** types — **44** abstract, **526** concrete).

---

## 1. Universal Laws (U1–U5)

### Law U1 — 100% Verb-First Naming & Identifier Hygiene

Every exported action function uses a canonical verb prefix or pure multiple-dispatch generic:

| Family | Pattern | Examples |
|---|---|---|
| Estimation | `estimate_<name>` | `estimate_var`, `estimate_panel_reg`, `estimate_negbin`, `estimate_kde` |
| Identification | `identify_<name>` | `identify_cholesky`, `identify_sign`, `identify_arias`, `identify_student_t` |
| Order / Rank Selection | `select_<qty>` | `select_lag_order`, `select_vecm_rank`, `select_factors`, `select_pvar_lags` |
| Hypothesis & Spec Tests | `test_<name>` | `test_adf`, `test_kpss`, `test_johansen`, `test_breusch_pagan`, `test_hansen_j` |
| Time-Series Filters | `filter_<name>` | `filter_hp`, `filter_hamilton`, `filter_beveridge_nelson`, `filter_x13`, `filter_bandpass` |
| Simulators & Truth | `dgp_<name>` / `true_<name>` | `dgp_var`, `dgp_panel`, `true_irf` |
| I/O & Acquisition | `download_<name>` / `parse_<name>` | `download_io`, `download_icio`, `parse_io`, `parse_icio`, `parse_wiod` |
| Collision-Prone IO Verbs | `io_<name>` | `io_impact`, `io_balance`, `io_multipliers`, `io_linkages`, `io_footprint` |
| Global / Scoped Config | `set_` / `get_` / `with_<name>` | `set_log_level`, `get_log_level`, `with_log_level`, `with_display_backend` |
| Pure Dispatch Generics | No model-type suffix | `steady_state`, `solve`, `transition`, `estimate`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `nowcast`, `report`, `plot_result` |

Additional U1 rules:
- **Lowercase `snake_case` `Symbol` enums**: Every `Symbol` option token is lowercase `snake_case` (e.g., `:two_step`, `:const_trend`, `:bic`, `:adf`, `:pxp`, `:ixi`, `:rwmh`). Uppercase tokens (`:C`, `:CT`, `:CS`, `:ADF`, `:BIC`, `:I`, `:II`) and underscore-omitted duplicates (`:twostep`, `:mh`) are forbidden.
- **ALL-CAPS type acronyms**: Multi-letter domain acronyms in type names use uppercase (`VARModel`, `MIDASModel`, `MIDASForecast`, `GARCHMIDASModel`, `SVARMAModel`, `IOMetadata`, `MSModel`).
- **Boolean predicates**: Every `is_*` function returns `Bool` strictly (never a diagnostic struct).

### Law U2 — Zero Dead Keywords & Silent Fallbacks

- Every exported keyword argument must be live and affect computation.
- Every `Symbol` keyword must validate its input and throw `ArgumentError` listing all valid values (even on degenerate paths such as `lags == 0`).
- Leaf estimation, spectral, and filter entry points must not accept unconstrained `kwargs...` that silently swallow misspelled keyword arguments.

### Law U3 — Canonical Cross-Pillar Keyword Core

All pillars share one canonical keyword vocabulary (extending `#1012` / `INFRA-05`):

| Concept | Canonical Keyword(s) | Notes & Banned Legacy Variants |
|---|---|---|
| Hypothesis significance | `alpha::Real=0.05` | Never `level`, `sig_p` |
| CI / credible coverage | `conf_level::Real` | `DEFAULT_CI_MACRO` (0.68) / `DEFAULT_CI_MICRO` (0.90); `level` reserved exclusively for `StatsAPI.confint` & `StatsAPI.coeftable`; never `ci_level`, `ci` |
| Posterior / fan quantiles | `quantiles` | Never `quantile_levels`, `qs` |
| Auto-selection sentinel | `:auto` or `nothing` | Never `0` when `0` is a valid numerical value (e.g., zero bandwidth) |
| Draw / replication counts | `n_draws`, `n_boot`, `n_sim`, `n_particles` | Posterior/MCMC (`n_draws`), bootstrap (`n_boot`), Monte Carlo simulation (`n_sim`), particle filters (`n_particles`); never `reps`, `nreps`, `n_samples`, `mc_reps`, `n_smc` |
| Burn-in | `burnin` (MCMC/sim), `burn` (DGP) | Never `n_burn`, `T_burn` |
| Iteration cap | `max_iter::Int` | Never `maxiter`, `iterations` |
| Numerical tolerances | `tol::Real`, `abstol::Real`, `reltol::Real` | Always `::Real`, never concrete `::T`; default via `default_abstol(T)` / `default_reltol(T)` |
| Reproducibility | `rng::AbstractRNG`, `seed::Union{Integer,Nothing}=nothing` | Always resolved via `_resolve_repro_rng(rng, seed)` |
| Deterministic terms | `trend::Symbol` | Lowercase (`:none`, `:constant`, `:trend`, `:both`, `:level`, `:const_seas`, `:const_trend_seas`); replaces `regression=`, `deterministic=`, `det_trend=`, `trend::Bool` |
| Information criterion | `criterion::Symbol` | `:aic`, `:bic`, `:hqic` |
| Innovation distribution | `dist::Symbol`, `nu::Real` | `:normal`, `:student_t`, `:ged` (never `innov=`, `df_idio=`) |
| Covariance / SE estimator | `cov_type::Symbol` | Never `vcov_type`, `se` |
| CI construction method | `ci_method::Symbol` | `:none`, `:analytical`, `:bootstrap`, `:theoretical`, `:credible`, `:simulation`; never `ci_type` |
| Kernel & bandwidth | `kernel::Symbol`, `bandwidth::Union{Symbol,Real}` | `bandwidth=:andrews` / `:auto`, `0` = zero lag |
| Horizon / periods / lags | `horizon`, `n_periods`, `lags` | Never `nperiods`, `T_periods`, `T_path`, `adflag`, `H`/`h` on plotters |
| Shock specification | `shock::Union{Int,Symbol,String}`, `shock_size` | Never `shock_idx`, `shock_index`, `magnitude` |
| Damping / central / exec | `damping`, `central::Symbol=:mean`, `verbose::Bool`, `threaded::Bool` | Never `dampen`, `relax`, `quiet`, `point_estimate` kwarg shadowing |

**Banned legacy keywords (automated gate):** `maxiter`, `ci_type`, `quantile_levels`, `vcov_type`, `n_samples`, `nreps`, `reps`, `thresh`, `quiet`, `n_burn`, `T_burn`, `ci_level`, `se`, `nperiods`, `adflag`, `sig_p`, `m_freq`, `shock_idx`, `shock_index`, `magnitude`, `dampen`, `relax`, `T_periods`, `T_path`, `n_smc`, `mc_reps`.

### Law U4 — Universal Positional Ordering

- **Data-first estimation**: `(data, orders...)` with observation-major `T_obs × n_vars` matrices (`AbstractMatrix`, `TimeSeriesData`, `PanelData`, `CrossSectionData`).
- **Model-first post-estimation**: `(model, [spec_or_arg], [horizon])`.
- **Serialization / export**: `(obj, path::AbstractString)`.
- **I/O streams**: `(io::IO, obj)`.
- **Scoped guards (`do`-block)**: `(f::Function, val)`.
- **Element-type override**: optional `::Type{T}` is always the 1st positional argument.
- **Container wrapper fidelity**: Wrappers in `src/data/convert.jl` preserve the exact positional order and keyword-vs-positional status of the underlying array methods.

### Law U5 — Type & Module Boundary Integrity

- Every abstract supertype is named `Abstract*` and exported (documented domain/exception bases: `MacroModelError`, `DSGEConstraint`, `OPPConstraint`).
- Every struct returned by an exported function is exported and parameterized over `{T<:AbstractFloat}` (no hardcoded `Float64` result structs; no unused `{T}` parameters on non-numeric config structs).
- Zero cross-pillar constructor leaks (e.g., `src/plotting/` defines only `plot_result` and rendering helpers — never model or solution constructors).

---

## 2. The 11 Pillar Constitutions

### Pillar 1 — `core`
- Logging uses the symmetric triad `get_log_level()` / `set_log_level(level)` / `with_log_level(f, level)` backed by `ScopedValue` (never mutating `Logging.global_logger()`).
- Internal matrix utilities (`MacroEconometricModels.robust_inv`, `safe_cholesky`, `safe_cholesky_jitter`) are unexported module internals that accept `::Real` tolerance keywords (never `::T`), unify jitter onto `rel_jitter::Real`, and support `AbstractMatrix{<:Integer}` and `ForwardDiff.Dual`.
- `AbstractStateSpaceModel` and `ReproFieldDiff` are exported; `companion_matrix` stays exported while internal VAR matrix plumbing helpers (`construct_var_matrices`, `extract_ar_coefficients`) remain unexported internals in `src/multivariate/var/`, not `src/core/utils.jl`.

### Pillar 2 — `math`
- Long-run variance/covariance consolidates onto `lrvar` and `lrcov` with `bandwidth::Union{Symbol,Real}=:andrews` (`0` means lag zero, never automatic selection), retiring triplicate `long_run_variance`/`long_run_covariance` wrappers.
- Bandwidth selection uses `optimal_bandwidth_andrews`.
- Covariance estimator structs carry no unused `{T}` parameters (`NeweyWestEstimator`, `DriscollKraayEstimator`), validate `kernel`, expose `variant::Symbol=:hc0` on `WhiteEstimator`, and support `prewhiten`/`XtX_inv` on `newey_west(::AbstractMatrix)`.
- State-space estimation is `y`-first (`estimate_statespace(y, ss)` / `estimate_statespace(y, build, θ0)`), uses `estimate_local_level` / `estimate_local_linear_trend`, canonical `max_iter` / `tol` / `include_intercept`, returns typed `StateSpaceForecast{T} <: AbstractForecastResult{T}`, and implements full `StatsAPI`.
- `ParameterTransform` accepts `AbstractVector{T}` bounds and provides unified `jacobian` / `log_jacobian`.

### Pillar 3 — `data` & `dgp`
- `PanelData(df, group_col, time_col; ...)` works alongside `xtset`; `panel_summary(d)` returns a structured `PanelSummary` (not `nothing`).
- Series/panel selectors accept `Union{Int,Symbol,AbstractString}` uniformly (`CrossSectionData`, `PanelData`, `to_vector`, `group_data`, `dropna`, `apply_filter`, `rename_vars!`); `keeprows` accepts `AbstractVector{Bool}` and `AbstractVector{<:Integer}`; `apply_tcode` and `inverse_tcode` work uniformly on containers; `apply_filter` supports `:x13` without `Float64` downcasting.
- `src/data/convert.jl` maintains zero signature drift (`acf`/`pacf`/`acf_pacf` take keyword `lags::Int=0` matching `spectral/acf.jl`) and covers all core estimators.
- All 36 `dgp_*` simulators share `(rng::AbstractRNG=Random.default_rng(); T::Int=..., [N::Int=..., n_vars::Int=..., burn::Int=...,] dist::Symbol=..., nu::Real=..., seed=nothing, ...)`, with analytical truth helpers prefixed `true_*`.

### Pillar 4 — `timeseries`
- All filters follow `filter_<name>` (`filter_hp`, `filter_hamilton`, `filter_beveridge_nelson`, `filter_baxter_king`, `filter_boosted_hp`, `filter_x13`, `filter_bandpass`), returning `<Name>FilterResult{T}` with `.trend`/`.cycle` and lowercase enums (`:hp`, `:hamilton`, `:beveridge_nelson`, `:baxter_king`, `:boosted_hp`, `:x13`, `:bic`, `:adf`, `:fixed`), with `alpha=` replacing `sig_p=`.
- All time-series/forecast-evaluation tests follow `test_<name>` (`test_gph`, `test_local_whittle`, `test_bounds`, `test_symmetry`, `test_fisher`, `test_bartlett_white_noise`, `test_sign_bias`, `test_nyblom`, `test_hansen_linearity`, `test_star_linearity`, `test_diebold_mariano`, `test_clark_west`, `test_mincer_zarnowitz`, `test_encompassing`), returning `<: StatsAPI.HypothesisTest`.
- Zero silent fallbacks: `estimate_sv` validates `dist ∈ (:normal, :student_t, :ged)`; `estimate_ardl` removes dead `trend`; `filter_x13` validates `model` and `transform`; `arch`/`garch` validate `method`; `fceval` validates `kernel` even at `lags == 0`; `spectral_density` rejects unknown keywords.
- `combine_forecasts(actual, F)` puts `actual` first; volatility estimators share positional `(p=1, q=1)`; SETAR/STAR share keyword `d=1`; `forecast` on `GARCHMIDASModel` and `MGARCHModel` returns `<: AbstractForecastResult{T}`; type acronyms use ALL-CAPS (`MIDASModel`, `MIDASForecast`, `GARCHMIDASModel`, `MSModel`).

### Pillar 5 — `multivariate`
- Pure generic `irf`, `fevd`, `historical_decomposition`, `forecast`, and `nowcast` dispatch uniformly across VAR, BVAR, VECM, PVAR, LP, Quantile VAR, FAVAR, GDFM, and Structural DFM (`space=:panel|:factor`, `method=:oirf|:girf`, `view=:spectral`). All bespoke type-prefixed wrappers (`lp_irf`, `pvar_irf`, `qirf`, `favar_panel_irf`, `nowcast_gdfm`, etc.) are retired.
- `estimate_*` fits models from data (`estimate_structural_lp`, `estimate_doubly_robust_lp`, `estimate_nowcast_dfm`/`bvar`/`bridge`, `estimate_svarma`, `estimate_sv_svar`); `identify_*` operates exclusively on fitted models with `(model, spec, horizon)` positional order; `select_<qty>` handles all lag/rank/factor order selection (`select_lag_order`, `select_vecm_rank`, `select_gmm_moments`, `select_factors`, `select_dynamic_factors`, `select_gdfm_factors`, `select_qfm_factors`, `select_pvar_lags`).
- `nowcast_news(model, X_old, X_new, target_period)` and `estimate_transition_params(Y, shock_var, state_var)` follow canonical ordering; `:two_step`, `taus`, `trend`, and unified BVAR `prior=` enums apply uniformly.

### Pillar 6 — `regression`
- Panel estimators use `estimate_panel_*` (`estimate_panel_reg`, `estimate_panel_iv`, `estimate_panel_logit`, `estimate_panel_probit`, `estimate_panel_cointreg`, `estimate_panel_qfm`) — never `estimate_xt*`. Count, nonparametric, and DiD estimators use `estimate_negbin`, `estimate_kde`, `estimate_kernel_reg`, `estimate_lowess`, `estimate_did_event_study`, `estimate_did_lp`.
- Tabular IV follows `(d, depvar, exog, endog, instruments; ...)` identically for `estimate_iv` and `estimate_panel_iv`; `gmm_objective(moment_fn, theta, data, W)` matches `estimate_gmm`; `estimate_ri_logit` keeps one canonical `(choices, attributes_or_payoff, env_id)` order.
- DiD estimators share micro 90% CI defaults (`DEFAULT_CI_MICRO`) and structured `Symbol` enums; `cov_type` uses one cross-estimator registry; `marginal_effects(m; type=:ame|:mem|:mer, conf_level=DEFAULT_CI_MICRO)` is uniform.
- Diagnostic tests use `test_<name>` (`test_white`, `test_breusch_pagan` on `RegModel` vs `test_breusch_pagan_lm` on `PanelRegModel`, `test_breusch_godfrey`, `test_glejser`, `test_harvey`, `test_reset`, `test_cusum`, `test_cusumsq`, `test_chow`, `test_hausman`, `test_hausman_iia`, `test_pesaran_cd`, `test_wooldridge_ar`, `test_modified_wald`, `test_fixed_effects`, `test_anderson_rubin`, `test_dispersion`, `test_brant`, `test_hansen_j`, `test_pretrend`, `test_negative_weights`, `test_ri_iia`).

### Pillar 7 — `teststat`
- 100% verb-first `test_<name>` across all unit-root, break, cointegration, panel, causality, normality, distribution, and specification tests, paired with `<domain>_summary` batteries (`unit_root_summary`, `panel_unit_root_summary`, `normality_summary`, `stationarity_summary`).
- `is_stationary(::VARModel)` returns `Bool` (matching `DynamicFactorModel`).
- `test_pedroni` separates `bandwidth=` (kernel bandwidth) from `lags=` (ADF lags).
- All deterministic-term options collapse onto lowercase `trend::Symbol`; bootstrap/MC controls use `n_boot::Int` + `(; rng, seed)`; all test results subtype `StatsAPI.HypothesisTest`.

### Pillar 8 — `structural`
- `smoother` / `particle_smoother` accept standard `T_obs × n_obs` `AbstractMatrix` / `TimeSeriesData` directly on `DSGESolution` / `EstimationProblem`.
- Conversions standardize on `to_abcd` and `to_state_space`; post-estimation/RI/counterfactual verbs align onto `check_invertibility`, `mcmc_trace`, `estimate_irf_matching`, `estimate_winberry`, `apply_behavioral`, `apply_information`, `marginal_likelihood`, `estimate_mode`, `test_coibion_gorodnichenko`, `counterfactual` / `counterfactual_*`, `estimate_opp`, `opp_sequence`, `opp_sensitivity`.
- Canonical keywords: `:rwmh` (never `:mh`), `solver=` orthogonal to `method=`, `damping`, `n_periods`, `shock`, `shock_size`, `central::Symbol=:mean` (zero `point_estimate` kwarg shadowing), `n_draws` / `n_sim` / `n_particles` / `burnin`.
- Complete exported abstract hierarchy: `AbstractStructuralModel`, `AbstractStructuralSolution`, `AbstractSteadyState`, `AbstractTransition`, `AbstractCounterfactual`, `AbstractInformationStructure`, `AbstractInformationCost`, `MitBlock`.

### Pillar 9 — `io`
- Collision-prone verbs carry the `io_` prefix (`io_impact`, `io_balance`, `io_aggregate`, `io_multipliers`, `io_linkages`, `io_footprint`, `io_price_model`, `io_network_stats`), while distinct domain names (`leontief`, `ghosh`, `leontief_inverse`, `ghosh_inverse`, `ras`, `gras`, `sda`, `hypothetical_extraction`, `production_network`, `bf_*`) stay concise.
- Baqaee–Farhi consolidates onto `ProductionNetwork` + parameterized `BFLocal{T}` / `BFEquilibrium{T}` with uniform `(dlogA, dlogL, dlogmu)` and `n_points`.
- `parse_io(path; source=:generic, ...)` dispatches `:icio` → `parse_icio` and `:wiod` → `parse_wiod`; downloaders standardize on `:icio` and `download_io(source, folder; overwrite=false)` / `download_<src>(folder; overwrite=false)` with lowercase `:pxp`/`:ixi`.
- `IOData{T} <: AbstractMacroData`, `AbstractIOResult`, all IO structs parameterized `{T<:AbstractFloat}` and exported (`LeontiefModel`, `GhoshModel`, `IOSourceTable`, `IOMetadata`, `nsectors`, `nregions`, `labels`), `closed::Bool=false` replacing Roman-numeral `type=:I/:II`.

### Pillar 10 — `reporting`
- 1-arg `report(x; ...)` and 2-arg `report(io::IO, x; ...)` share 100% symmetric keyword signatures and return `nothing`.
- `long_table` uses 0-based `0:H-1` horizons for IRFs, 1-based `1:H` for forecasts/FEVDs, column name `time` everywhere, and 1-to-1 consistency with `Tables.jl`.
- `refs([io::IO], x; format=get_display_backend())` validates the 4 canonical formats (`:text`, `:latex`, `:html`, `:bibtex`); `warranty([io])` and `conditions([io])` accept an optional `IO`.
- `point_estimate`, `has_uncertainty`, and `uncertainty_bounds` cover all estimation, IRF, FEVD, HD, forecast, and counterfactual result structs.

### Pillar 11 — `plotting`
- Test plotters use `alpha::Real=0.05` (retiring `level::Int=5`); CI plotters use `conf_level` and `show_bands::Bool=true`.
- All `plot_result` methods conform to `docs/plotrule.md` C2/C3 (`var`, `shock`, `vars`, `var_labels`, `shock_labels`, `horizon`, `lags`, `quantiles`, `max_eigs`, `max_points`, `n_bins`, `title::String=""`, `save_path::Union{AbstractString,Nothing}=nothing`) and `save_plot(p, path::AbstractString)`.
- `view=` uses descriptive domain symbols (zero `:default`, `:eigvals`, `:corr`, `:densities`, `:path`, `:resid`, `:variance`).
- Zero model or solution struct constructors inside `src/plotting/`.

---

## 3. Automated Enforcement (`test/harness/api_lint.jl`) & Wave Ratchet

`test/harness/api_lint.jl` enforces 10 deterministic method-table, reflection, export-hygiene, and boundary gates in CI:

1. **Gate 1 — Strict `INFRA-05` Banned Kwargs**: Zero legacy kwargs (`maxiter`, `ci_type`, `quantile_levels`, `vcov_type`, `n_samples`, `nreps`, `reps`, `thresh`, `quiet`, `n_burn`, `T_burn`, `ci_level`, `se`) and zero `level=` outside `StatsAPI.confint`/`coeftable`.
2. **Gate 2 — Verb-First Export Naming**: Zero new `*_test`, `*_filter` (except `apply_filter`), bare filters, `estimate_xt*`, or bespoke Pillar-5 IRF/FEVD/forecast wrappers.
3. **Gate 3 — Extended API-Track Banned Kwargs**: Zero new `nperiods`, `adflag`, `sig_p`, `m_freq`, `shock_idx`, `shock_index`, `magnitude`, `dampen`, `relax`, `T_periods`, `T_path`, `n_smc`, `mc_reps`.
4. **Gate 4 — Abstract Type Integrity (U5)**: Every `Abstract*` type exported; every exported abstract type named `Abstract*` (save documented domain/exception bases).
5. **Gate 5 — `report(x)` ↔ `report(io, x)` Symmetry (Strict)**: Zero keyword asymmetries between 1-arg and 2-arg `report` methods.
6. **Gate 6 — Matrix Utility `::Real` Tolerance Probe**: Verifies `Float32` matrices accept `Float64` tolerance keywords on internal matrix kernels (`MacroEconometricModels.robust_inv`, `safe_cholesky`, `safe_cholesky_jitter`).
7. **Gate 7 — Plotting Module Boundary (U5)**: Zero model/solution struct constructors inside `src/plotting/`.
8. **Gate 8 — Constitution & Trademark Hygiene**: Verifies `docs/apirule.md` presence, U1–U5 and 11-pillar coverage, and zero proprietary software trademarks.
9. **Gate 9 — Zero Duplicate Exports**: Verifies `src/exports.jl` contains zero duplicate export identifiers.
10. **Gate 10 — Export-Surface Hygiene (ADR-01)**: Verifies internal symbolic AST constructors (`sym_*`, `parse_symexpr`, `to_expr`), bytecode kernels (`TapeOp`, `TapeKernel`, `PackedKernel`), concrete compiler passes (`*Pass`, `default_passes`, `kernel_jacobians`, `kernel_hessian`, `lower_sticky_truncation`, `ssj_arg_order`), and low-level numerical/estimator plumbing helpers (`robust_inv`, `safe_cholesky`, `safe_cholesky_jitter`, `numerical_gradient`, `construct_var_matrices`, `extract_ar_coefficients`, `gen_dummy_obs`, `gmm_sandwich_vcov`, `linear_gmm_solve`, `lms_project_B`, `ssvarma_filter_shocks`) remain unexported module internals rather than polluting `names(MacroEconometricModels)`.

Pending pre-overhaul violations are tracked in bidirectional wave-bucketed ratchet sets (`_API02_PENDING_*` through `_API06_PENDING_*`): any new violation fails immediately, and every wave `API-02` through `API-06` empties its bucket until zero allowlist entries remain in `v2.0.0`.

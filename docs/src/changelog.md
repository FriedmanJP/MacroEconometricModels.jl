# [Changelog](@id changelog)

Release highlights for MacroEconometricModels.jl, newest first. This is a highlights-level summary of
each release, not a commit-by-commit log. Versions marked with correctness fixes changed numerical
output, not just documentation.

---

## v2.2.4 (2027-01-02)

Inference rigor, collinearity hardening, reporting consistency, staggered DiD aggregation, and relocated-binary reproducibility release resolving six verified issues (`#1180`–`#1185`).

- **Fail-Closed `ci_method` Validation Across IRF and Forecast Methods (`#1180`)**:
  - Validated `ci_method` upfront in `irf(::VARModel)` (`:none`, `:bootstrap`, `:theoretical`, rejecting unknown tokens while preserving `:theoretical` rejection on set-identified and residual-dependent methods and retaining the asymptotic Wishart+Normal Monte Carlo `:theoretical` branch in `_simulate_irfs` for non-`:cholesky`, `stationary_only = true`, and `apply_unit_effect = true`), and replaced the silent zero-array fallback in `_simulate_irfs` on unsupported `ci_type` with `ArgumentError`.
  - Validated `ci_method` in `forecast(::FactorModel)` (`:none`, `:theoretical`, `:bootstrap`), `_vecm_reject_svec_ci`, and all 11 deterministic structural `irf` dispatches (`_GEInfoSolution`, `SimsKalmanSolution`, `MultiBlockRISolution`, `ABCDSystem`, `InnovationsRepresentation`, `PerturbationSolution`, `DSGESolution`, `ProjectionSolution`, `StickyInfoSolution`, `HADSGESolution`, `SSJEconomySolution`) plus `_sss_irf` (`:none` only).
- **Near-Singular Collinearity Parity and Negative-Variance Guards (`#1181`)**:
  - Added `_safe_diag_se` and `_equilibrated_cond` in `src/core/utils.jl` to map tiny negative round-off variances (`>= -1000 * eps(T) * scale`) to `0.0`, genuine negative or non-finite variances to `NaN` (with one summary warning), and evaluate column-equilibrated condition numbers so pure unit scaling never false-triggers rank deficiency.
  - Replaced all remaining `sqrt.(max.(diag(...), zero(T)))` variance-to-SE clamps across `src/core/`, `src/data/`, `src/multivariate/`, `src/plotting/`, `src/regression/`, `src/reporting/`, `src/structural/`, `src/teststat/`, and `src/timeseries/` with `_safe_diag_se` (preserving the MCMC proposal scale floor in `src/structural/estimation/problem.jl`).
  - Eliminated pivoted-QR versus `pinv` covariance mismatches in `estimate_reg` (`(X'X)⁻¹` computed directly from the active pivoted QR factor, WLS post-filter omitted vcov and `NaN` `DataFrame` inference, rank-aware equilibrated eigendecomposition `_ols_f_test`), tightened `_detect_collinear_columns` / `_resolve_collinearity` (`eff_rtol = max(rtol, sqrt(eps(T)))`, `@warn` on omitted columns), and expanded `collinearity = :omit | :error` support across `estimate_iv`, `estimate_qreg`, `estimate_robust`, `estimate_panel_iv`, `estimate_logit`, `estimate_probit`, `estimate_poisson`, `estimate_negbin`, `estimate_tobit`, `estimate_truncreg`, `estimate_sur`, and `estimate_3sls`.
  - Aligned `_coef_nt_simple` and `Tables.jl` coefficient tables with display degeneracy semantics (`NaN` SE, statistic, p-value, and CI bounds on omitted or non-positive/non-finite SE rows), exposed `omitted::Vector{Bool}` on `RegModel`, `PanelRegModel`, `ARDLModel`, and `DIDResult`, and guarded zero/non-finite SE divisions in `EventStudyLP`, `LPDiDResult`, and `tables_reg.jl`.
- **Unit-Root Critical-Value Surfaces, Weak-IV Tables, P-Values, and Test Metadata (`#1182`)**:
  - Reconciled `test_adf` and `test_pp` docstrings and added `cv_method::Symbol = :cheung_lai` (`:cheung_lai` default MacKinnon 1996 plus Cheung and Lai 1995 finite-sample `(1/T, p/T)` lag adjustment, or `:mackinnon2010` MacKinnon 2010 finite-sample response-surface critical values with asymptotic MacKinnon 1994/1996 p-values).
  - Extended `test_weak_instruments` for `LPIVModel` and raw `F_stats` vectors with `cv_type` (`:staiger_stock`, `:stock_yogo_size`, `:stock_yogo_bias`, `:mop_effective`), `max_bias`, `max_size`, Stock and Yogo (2005) Tables 5.1/5.2 critical-value dictionaries, and Montiel Olea and Pflueger (2013) HAR-robust `effective_F` and `mop_cv_10pct` fields while honoring explicit `threshold` overrides on `LPIVModel`.
  - Added monotone tail-exact p-value helpers (`_ng_perron_pvalues`, `_dfgls_m_pvalues`, `_hegy_pvalues`) wired into `src/reporting/tables_ts.jl` so `NgPerronResult`, `DFGLSResult` M-statistics, and `HEGYResult` export finite `Float64` `p_value` entries (`missing` only for untabulated `F_seasonal`/`F_all`).
  - Re-exported `DataFrames.metadata` and implemented `DataFrames.metadata`, `metadatakeys` (`NTuple{11,String}`), and `DataAPI.metadatasupport` across all 49 hypothesis-test and diagnostic result types in `src/teststat/metadata.jl`, copying specification metadata (`h0`, `h1`, `cv_source`, `pvalue_method`, `tail`, `nobs`, `lags`, `bandwidth`, `kernel`, `deterministic`, `reference`) onto `DataFrame(r)`.
- **Uniform `conf_level` Support Across `report` and `Base.show` (`#1183`)**:
  - Threaded `:conf_level` through `IOContext`, `Base.show`, and symmetric 1-arg/2-arg `report(; conf_level = ..., repro = ...)` across all time-series, volatility, ARDL/NARDL/PMG/MIDAS, cointegrating-regression, multivariate (`LanneLuotoGMMResult`, `QuantileFactorPanelModel`, `QuantileVARModel`, `PVARModel`, `SVARModel`, `FAVARModel`, `AbstractFactorModel`), and structural (`DSGEEstimation`) result types, pulling `ARDLLongRun` out of the unparameterized `report` loop.
- **Callaway and Sant'Anna `cband`, `aggte`, `DIDAggResult`, and Unified Calendar Grids (`#1184`)**:
  - Extended `DIDResult{T}` with seven fields ahead of trailing `manifest` (`band_type`, `crit_value`, `group_time_axis`, `all_times`, `group_time_se`, `cell_ng`, `cell_infl`), preserving backward-compatible 25-arg and 32-arg `DIDResult{T}` / `DIDResult` outer constructors and JLD2 v2 `serial_field_default` shims.
  - Added `cband::Bool = (method === :callaway_santanna)` to `estimate_did` (Mammen 1993 multiplier-bootstrap simultaneous sup-`t` bands when `true`, analytical pointwise normal intervals when `false`), switched Callaway and Sant'Anna `overall_att`/`overall_se` to cohort-size-weighted post-treatment `(g, t)` aggregation with full doubly-robust and weight-estimation influence functions, and unified `group_time_att` onto the sorted `:calendar` `all_times` grid across `:callaway_santanna`, `:bjs`, `:sun_abraham`, and `:did_multiplegt`.
  - Exported `DIDAggResult` (registered for JLD2 v2 serialization, `StatsAPI`, `Tables.jl`, `show`, and `report`) and `aggte(r::DIDResult; type = :dynamic, cband = ..., conf_level = ..., n_boot = 1000, balance_e = nothing, min_e = -Inf, max_e = Inf, rng = nothing, seed = nothing)` implementing Callaway and Sant'Anna (2021, Table 1) `:simple`, `:group`, `:calendar`, and `:dynamic` aggregations, plus `band_type`, `crit_value`, and `conf_level` columns in `DIDResult`/`DIDAggResult` tables and `ci_type`/`conf_level` columns in `QuantileImpulseResponse` tables.
- **Compile-Time Provenance Fallbacks for Relocated Builds (`#1185`)**:
  - Captured `_REPRO_COMPILED_PKG_VERSION`, `_REPRO_COMPILED_DEPS`, `_REPRO_COMPILED_DEP_VERSIONS`, and `_REPRO_COMPILED_GIT_INFO` (supporting git commits, manifest `git-tree-sha1`, and registry package slugs) at include/precompile time in `src/core/repro.jl` so relocated builds lacking `Project.toml` or `.git/` preserve package version, dependency versions, and provenance metadata instead of returning `"unknown"` or `{}`.
  - Updated `_repro_blas_config()` to report `LinearAlgebra.BLAS.lbt_get_config()` when available.

---

## v2.2.3

Empirical correctness, finite-sample bootstrap inference, covariance, optimization, and structural-estimation release resolving 10 verified issues (`#1169`–`#1178`), including Stine (1987) residual centering and degrees-of-freedom rescaling across all residual-bootstrap paths, exact FastICA and JADE M-estimator sandwich standard errors, cadence-aware staggered DiD and panel causality, exact multi-way FE Prais–Winsten GLS, and Candès–Sing-Long–Trzasko SVT degrees of freedom in panel matrix-completion imputation.

- **Centered, Stine-Rescaled Residual Bootstraps Across All Pillars (`#1169`)**:
  - Added `_bootstrap_residual_pool` in `src/core/bootstrap_schemes.jl` to center finite residual entries (preserving non-finite missing-proxy entries) and apply Stine (1987) `sqrt(T_fin / (T_fin - k_j))` degrees-of-freedom rescaling by default across `_resample_residuals`, `_resample_residuals_with_z`, `_resample_uz`, `_resample_for_method`, and `_estimate_var_bias` (rescaling residuals `U` only, never external instruments), and added `dof_adjust::Bool = true` to `irf(::VARModel)`, `irf(::LPModel)`, and `historical_decomposition(::SVARModel)`.
  - Wired centering and Stine degrees-of-freedom rescaling across `StructuralLP`, `FactorModel`, `DynamicFactorModel`, `GeneralizedDynamicFactorModel` (standard and FHLR), `CointegratedGDFM`, `StructuralDFM` (`:fglr` and `:fhlz`), `QuantileFactorModel` standard-error bootstrap and constancy tests, `test_label_stability`, `NARDLModel` dynamic-multiplier bootstrap (`k_eff = count(.!omitted)`), SETAR (`ThresholdModel`) per-regime and pooled fallback forecast bootstraps, `STARModel` forecast bootstraps, VAR coefficient bootstraps in `counterfactual_history` and policy causal effects, `test_westerlund` residual and AR(`p`) sieve bootstraps, and `test_sadf`/`test_gsadf` wild-bootstrap AR(`p`) residual tails.
- **VECM, Dynamic Panel VAR, Non-Gaussian ICA, and BVAR Subsampling (`#1170`, `#1171`, `#1172`)**:
  - Included the cointegrating trend term in Engle–Granger `case == 5` deterministic recovery and aligned `ncoefs(::VECMModel)` and `test_granger(::VECMModel)` with Johansen (1995) Cases 1–5 (restoring restricted constant and trend terms inside the ECM for Cases 2 and 4; `#1170`).
  - Changed `estimate_pvar` `min_lag_endo` default to `nothing`, resolving to `1` for `transformation = :fod` (Arellano and Bover 1995 forward orthogonal deviations) and `2` for `transformation = :fd` (first differences) while preserving explicit positive-integer overrides (`#1171`).
  - Replaced plug-in standard errors in `identify_fastica` (`:deflation` and `:symmetric`, with row-sign alignment preventing Jacobian cancellation on mixed super- and sub-Gaussian shocks) and `identify_jade` with exact `n^2` M-estimator sandwich covariances using column-equilibrated SVD inversion, and preserved `post.dates` in `_subsample_bvar_posterior` (`#1172`).
- **Structural DFM, FHLZ/FHLR Factors, State-Dependent LP, and LP-FEVD (`#1173`, `#1174`)**:
  - Fixed `_sdfm_proxy_H` to project onto the normalizing observable loading vector `Lambda[i_norm, :]` (eliminating `r > q` dimension mismatches and `q`-fold `first_stage_F` inflation), made the `_fhlz_fit_block_var` ridge cushion decay as `O(1 / T)` beyond `T = 300`, removed the spurious `VAR(1)` refit on whitened `:fhlz` innovations in `_sdfm_one_boot_irf` (using Mammen weights when `:wild` with `:rademacher` is requested), removed point-forecast quantile clamping in `_forecast_sdfm_fhlz`, and trimmed leading `s_use` zero-padded rows before estimating `F_mean`, `Phi_F`, `idio_var`, and bootstrap pools in `_forecast_gdfm_fhlr` (`#1173`).
  - Scaled the `estimate_transition_params(; method = :grid_search)` `gamma` grid inversely with `std(state_var)` for scale invariance, and applied residual degrees-of-freedom corrections in `_r2_residual_variance` (`LP-FEVD :lp_b`) and `_simulate_from_var` (`#1174`).
- **Penalized Regression, Staggered DiD, Panel Causality, Panel FE/RE, and RI Logit (`#1175`, `#1176`, `#1177`)**:
  - Removed the `alpha < 1e-2` path discontinuity in `estimate_elastic_net` (`eff_min_ratio = lambda_min_ratio * max(alpha, 1e-3)`), and internally standardized predictors with a dimensionless ridge first stage (`lambda_0 = 1e-3`) and response-scaled tolerance in Adaptive LASSO `_weights` so `standardize = false` stays scale-equivariant (`#1175`).
  - Propagated calendar panel step `dt = _panel_time_step(...)` across `:callaway_santanna`, `:sun_abraham`, `:bjs`, and `test_dh_causality` (matching `:twfe`, with `reference_period = -dt`) for biennial and multi-year panels, delegated `_double_demean_impl` and `_double_demean_matrix` to Irons–Tuck accelerated `absorb_fe` (`max_iter = 2000`, `tol = 1e-12`), and marked unobserved Callaway–Sant'Anna horizons in `DIDResult.omitted` with `NaN` ATT, standard error, and confidence bounds (`#1176`).
  - Pruned zero-within-variance time-invariant columns before internal FE inversion and `dof_fe = max(n - N - k_tv, 1)` in `_estimate_re`, added exact Prais–Winsten transformed non-entity FE dummy projection (`_prais_winsten_absorb_fe`) for multi-way and two-way FE models with `ar1 != :none`, and upgraded `estimate_ri_logit` with diversified multi-start optimization, damped descent off consideration-set boundaries, singular-gradient Nelder–Mead escape, and Hessian/wall degeneracy checks (`#1177`).
- **Multiple Imputation, Bridge Sampling, and `NoisyChannel` Information Structures (`#1178`)**:
  - Replaced hard-rank degrees of freedom in `_mi_mc_nnm_boot` with the exact Candès, Sing-Long, and Trzasko (2013, Theorem 1) rectangular SVT effective degrees-of-freedom formula (`_mi_svt_df`, inflation capped at `2.0`).
  - Caught boundary `ArgumentError`/`DomainError` transforms in `_bridge_sampling_ml` and filtered `log_post[keep]` consistently to prevent row misalignment.
  - Replaced invalid `NoisyChannel.precision` accesses in `implied_cg_slope` (`_noisy_channel_cg_slope` via `tr(H' * Sigma_v^{-1} * H) / n`) and `_instantiate_info_decl` (`:noisy` and `:noisy_channel`, supporting `:precision`, `:sigma_v`, `:noise_std`, and multivariate channels).

---

## v2.2.2

Comprehensive empirical econometrics correctness, precision, statistical-contract, reporting, and visualization release resolving all 149 audited defects across the 12-wave empirical model audit (`#1149`–`#1161`) and updating the scheduled Codecov upload action (`#1162`).

- **Data Architecture, Calendar-Aware Panel Operators, Reversible Transforms, Imputation, and HAC/LRV (`#1149`)**:
  - Enforced calendar-step `time_id` adjacency (preventing false contiguous bridging across panel gaps), chronological `time_id` sorting and order restoration, scalar selector acceptance, and positive-denominator growth-rate validation across `lag_panel`, `lead_panel`, `diff_panel`, `growth_rate`, `rolling_stat`, and `transform_within`, plus strict binary `{0, 1}` treatment and selector resolution across `src/data/convert.jl` and `estimate_rdd`.
  - Fixed stationary ARMA unconditional mean centering (`c / (1 - sum(phi))`) in multiple-imputation forecast paths, relative ULP zero-between-variance `fmi = 0` handling in `pool_mi`, count-vs-log-`tcode` domain precedence in `:mice`, all-`NaN` row mean backfilling and `fill_edges` handling in Family-C single imputation, `(n - 1) / n` MLE covariance scaling and constant-column guards in Little's MCAR test, and fresh dictionary copying in `rename_vars!`.
  - Fixed `invert_transform` row offsets, out-of-sample calendar date extension, cross-covariance and draw-based forecast intervals, `VECMForecast` difference reconstruction, and `tcode = 7` recovery.
  - Upgraded `src/core/covariance.jl` and `src/core/lrvar.jl` with canceling-column Newey–West (1994) plug-in fallbacks, fractional `Real` Andrews (1991) kernel bandwidths (`j / bw` scaling and `j = 0 -> 1`), exact Lyapunov VAR(1) prewhitening with boundary clamping, optional `demean = false` in `driscoll_kraay`, and singleton leverage-1 zeroing (`h_ii >= 1`) plus `n > k` degree-of-freedom guards in `white_vcov` (`:hc1`, `:hc2`, `:hc3`).
- **Trend-Cycle Filters, Pure-Julia X-13ARIMA-SEATS, Spectral Analysis, Kalman State-Space, and Volatility (`#1150`, `#1151`, `#1152`)**:
  - Fixed X-13 multiplicative polynomial expansion (`_x13_expand_arma_polynomial`), `_x13_armafl!` lag-drop bounds, stationary `(d = 0, D = 0)` RegARIMA mean retention and SEATS trend centering, canonical spectral admissibility verification with automatic X-11 fallback, centered Easter regressors (`1 / frequency`), and `n = 36` `(0, 1, 1)(0, 1, 1)_{12}` candidate inclusion; hardened degenerate Beveridge–Nelson `:statespace`, `BigFloat` Fisher exact periodicity, scale-invariant demeaned QR `pacf`/`acf`/`ccf`/`cross_spectrum`, `2 * n^(2/3)` Welch defaults, zero-DC Daniell smoothing with Satterthwaite boundary degrees of freedom, `T >= 20` ADF boosted HP, and Baxter–King / ideal bandpass DC and transfer-function handling.
  - Forwarded `init_mode = :diffuse` through `estimate_statespace`, populated exact diffuse prefix innovations and Kalman gains with precision-scaled tolerances in `src/core/kalman_kernel.jl`, switched all five steady-state Riccati checks to scale-relative Frobenius norms with positive-diagonal sequential guards, added `theta_inverse` display-to-builder mapping and `Z_tv` time-varying observation simulation smoothing, and made `_numerical_hessian`, `_dlyap`, `ForwardDiff.Dual` SARIMA/ARFIMA likelihoods, clamped boundary standard errors (`NaN`), and `Float32` CSS tolerances precision-safe.
  - Standardized `estimate_sv` returns internally (restoring `mu` and `h` by `2 * log(s)`) with unit-variance Student-`t` scale mixtures, fixed pre-sample EGARCH zero-news initialization, `EGARCH(:student_t)` infinite unconditional variance domains, overflow-safe logit simplex transforms, constant-series `DataValidationError` guards across all 14 volatility estimators, aligned `GARCHMIDASModel.dates`, and routed all univariate GARCH and dynamic `SVModel` (`rho`, `nu`) tables through `Float64`-promoted delta-method `StatsAPI.stderror`.
- **Nonlinear Time Series, ARDL/MIDAS, VAR/BVAR/VECM/PVAR, Structural and Non-Gaussian SVAR, LP, Factors, FAVAR, and Nowcasting (`#1153`, `#1154`, `#1155`, `#1156`)**:
  - Added overflow- and `Dual`-safe logistic/Markov transitions, normalized log-space `:beta3` MIDAS weights with analytical Jacobians, preserved `MIDASModel` `varnames`/`theta`/`dof_residual`, distinguished `:ms_ar` from `:regression` tables, added positive-semidefinite Bartlett fallbacks in Diebold–Mariano and Clark–West tests, validated `test_bounds` case compatibility, and hardened CointReg and PMG solvers.
  - Preserved `Float32` precision in `estimate_var`, switched `VARModel` parameter tables to `T_eff - k` degrees of freedom, unified `true_var_irf` and `true_var_fevd` on `H` horizons (`h = 0..H-1`, matching `irf` and `fevd`), fixed `MinnesotaHyperparameters` diffuse intercept and `sqrt(n)` covariance dummy scaling, verified feasibility and full Gaussian likelihoods in `conditional_forecast`, fixed `QuantileVARModel` impact `tau_profile[1]`, constructed nonsingular `[alpha_perp'; alpha']` SVEC rotations with VECM restriction rank checks, added `fevd` and `hd` for `MFVARPosterior`, and overhauled `estimate_pvar` for calendar-gapped panels, common-sample `pvarmmsc`, centered `J`-tests, and System-GMM intercept tables.
  - Added `ProxySVARResult.shocks` with `Missing`-instrument handling and subsample reliability, signed `label_shocks(::LMSSVARResult)`, Antolín-Díaz and Rubio-Ramírez (2018) narrative importance weights in Bayesian IRFs and FEVDs, `MarkovSwitchingSVARResult.Sigma_emp`, joint `(B, Sigma)` Blanchard–Quah delta-method standard errors and strict `A = I` validation, complete `SVSVARResult` structural fields, Šidák-adjusted `test_lambda_distinct`, `lag >= 1` `identify_lewis_tvv`, and `Float32`/rank-deduplicated Arias identification.
  - Corrected `forecast(::LPModel)` origin shock inclusion, diagonal `Vh[var_idx, var_idx]` `LPModel` table standard errors, raw-centered `LPFEVD(bias_correct = false)` intervals, strict binary propensity treatment validation, `Float32` two-step DFM preservation, 0-based `QFMICResult` and `AhnHorensteinResult` factor selection, `cov_type` forwarding in `estimate_qfm(:auto)` and rearrangement-monotone `_empirical_cdf`, non-standardized `GDFM` mean restoration in `forecast` and `nowcast`, `forecast(::BayesianFAVARPosterior)` plus `slow_indices` and `burnin = 0` honoring, posterior-draw `uncertainty_bounds(::VBQuantileFAVARPosterior)`, and full 5-lag Mariano–Murasawa contributions in `plot_result(::NowcastResult; view = :contributions)`.
- **Regression, Causal Inference, Hypothesis Testing, Input-Output, and Unified Cross-Cutting Protocols (`#1157`, `#1158`, `#1159`, `#1160`, `#1161`, `#1162`)**:
  - Added alternating multi-way FE residual projection in `wild_cluster_bootstrap(::PanelRegModel)`, LP basis-zero exclusion in quantile-regression sparsity standard errors, rank-adjusted Moore–Penrose Anderson–Rubin statistics and intervals, `:bic` and multi-size selection paths in `SelectionResult`, effective `df_star` `StatsAPI.adjr2(::PenalizedRegModel)`, `predict` on `RobustRegModel`/`SURModel`/`ThreeSLSModel`, log-space cluster `F` denominator recovery, and collinearity-omitted `influence_stats`/`test_chow`.
  - Included baseline Category 1 (zero-sum across outcomes) and `conf_level` forwarding in `MultinomialMarginalEffects`, added `cov_type` fields and Stage-1 convergence propagation across `TobitModel`, `TruncRegModel`, and `HeckmanModel`, flagged quasi-complete separation (`converged = false`) on constant binary outcomes, validated positive count `exposure`, and stored rank-adjusted `GMMModel.j_df`.
  - Fixed `test_modified_wald` (`df = N - 1`, `N >= 2`, `T_i / (T_i - 1)` fourth moments), simultaneous Gaussian-multiplier sup-`t` uniform confidence bands in `confint(::DIDResult)` for Callaway–Sant'Anna estimators, `loggamma`-stabilized conditional FE logit null likelihoods and active-row slicing, open-support RDD boundary exclusion, and multi-year `:twfe` cadence plus `clean_controls = true` display in `EventStudyLP`.
  - Introduced column-equilibrated QR primitives across unit-root, cointegration, and structural-break regressions plus prescaled `test_ljung_box_squared` (eliminating `1e8`-scale breakdown and `1e-5` underflow), fixed label-aware MRIO `io_aggregate` for unassigned final-demand categories and 1-to-1 region renames, registered `LeontiefModel` and `GhoshModel` for JLD2 v2 serialization, and accepted `normalize = :unit` in `policy_causal_effects`.
  - Completed package-wide `StatsAPI`, `Tables.jl` (`Tables.istable`, `coef_table`, `long_table`, name-keyed multi-model `report(m1, m2)` without placeholder `(1.0000)` standard errors, uniform `report(; conf_level = ...)`), `refs()` (`data/references.toml`), and `plot_result` (`AbstractString` `save_path`, `Symbol`/`AbstractVector` selectors, `alpha = 0.05` docstring parity, and 39 new `plot_result` dispatches), and updated `codecov/codecov-action` to `v7.2.0` (`#1162`).

---

## v2.2.1

Correctness, numerical accuracy, solver contract, and startup-latency release resolving 18 structural, heterogeneous-agent, DSL, estimation, and counterfactual issues (`#1129`–`#1146`) and extending `XLSX` compatibility to `0.14` (`#1147`).

- **Heterogeneous-Agent Solvers: SSJ Realization, High-Frequency EGM, Reiter Timing, and Non-Uniform CT Grids (`#1129`, `#1133`, `#1137`, `#1145`)**:
  - Replaced `0.999` eigenvalue rescaling in `SSJ` state-space realization with interior-prefix noise-filtered Ho–Kalman identification and real Sylvester Riesz–Schur stable-subspace decoupling, returning genuinely explosive sequences unscaled with `eu = [0, 0]` (`#1129`).
  - Added asymptotic CRRA permanent-income MPC initialization, contraction-gap iteration and tolerance scaling (`min(1 - β, 1 - βR)`), return-impatience short-circuiting (`βR >= 1`), generalized `-c * dt` consumption weights, strict non-expanding explicit `bounds` enforcement, and inner block convergence propagation for high-frequency discrete-time HA steady states (`#1133`).
  - Fixed Unicode parameter fallbacks in `Reiter` lowering and added `capital_timing = :auto | :end_of_period | :predetermined` to `solve(econ, Reiter())` so end-of-period and predetermined capital conventions match `SSJ` and MIT transitions (`#1137`).
  - Added non-uniform wealth grid support (`a_grid` and dual finite-volume quadrature weights with mass-adjoint KFE `A' m = 0`) across `CTAiyagari` and continuous-time `@agent` blocks (`#1145`).
- **Representative-Agent Solvers, Estimation, OccBin, Determinacy, and Global VFI/Projection (`#1130`, `#1131`, `#1132`, `#1134`, `#1135`)**:
  - Wired `PerturbationSolution` (`order >= 2` pruned state-space and particle filtering), `ProjectionSolution`, `SSJEconomySolution`, and multi-lag `@observe` measurement equations cleanly into `EstimationProblem` (`#1130`).
  - Added `anticipated::Bool = false` across one- and two-constraint `occbin_solve` paths alongside the Guerrieri–Iacoviello unanticipated multi-shock default (`#1131`).
  - Enforced strict Blanchard–Kahn determinacy guards (`allow_indeterminate = false`) on `DSGESolution` simulation and IRF entry points while silencing spurious per-iteration indeterminacy warnings inside estimation, SMC, and identification search loops (`#1132`).
  - Upgraded global `VFI` to twice-differentiable cubic B-spline value interpolation, Brent 1D optimization, tighter `[0.75, 1.25]` capital bounds, direct Chebyshev-node policy re-maximization, and exact auxiliary static FOC multiplier recovery, dropping RBC Euler residuals by over two orders of magnitude (`#1134`).
  - Recorded `state_timing` on `ProjectionSolution` and added `timing = :native | :pre_shock | :post_shock` conversion to `evaluate_policy` and `:post_shock` Euler evaluation in `max_euler_error` (`#1135`).
- **DSGE-VAR, Policy Counterfactuals, DSL Validation, Reporting, and Precompilation (`#1136`, `#1138`–`#1144`, `#1147`)**:
  - Extended `to_abcd`, `dsge_var_prior`, `marginal_likelihood`, `select_dsge_var_lambda`, and `estimate_dsge_var` to `SSJEconomySolution` and `Economy` with `TimeSeriesData` observable matching, and corrected `dsge_var.md` function names (`#1136`).
  - Enabled exact zero outcome weights (`lambda` with non-negative, not-all-zero entries) across `policy_loss`, `optimal_policy`, `opp`, and `constrained_opp`, and documented the `1/2` quadratic loss convention, horizon-edge truncation, and `apply_behavioral` sign-reversal dynamics (`#1138`, `#1139`).
  - Added compile-time `SpecificationError` diagnostics for duplicate equation/constraint labels, out-of-bounds parameter defaults, and comma-separated `@parameters` assignments (`#1140`, `#1141`).
  - Clarified `1σ` unit-innovation scaling across perturbation, pruning, perfect-foresight, and OccBin documentation (`#1142`), expanded `src/precompile.jl` with compact nonlinear RA and 1-asset HA workloads to cut structural TTFX while keeping clean-depot precompile RSS under 3.5 GB (`#1143`), distinguished pure `MLE()` from `MAP()` in `PosteriorMode` display with Unicode `σ` and declared parameter bounds, and displayed both level and solver-coordinate columns for `:log`-scaled steady states (`#1144`).
  - Extended optional `XLSX` extension compatibility to `0.13, 0.14` (`#1147`).

---

## v2.2.0

Feature, ergonomics, data/imputation, policy counterfactual, structural DSL, and full-manual verification release delivering 76 new exported functions and types across the v2.2 roadmap (`#1118`–`#1125`), paired with a 193-page documentation and plotting overhaul and >= 95% line coverage across all new v2.2 subsystems.

- **Calendar Time-Index Propagation, Collision-Free X-Axes, and Two-Tier Fixed-Decimal Reporting (`#1118`, `#1124`)**:
  - Propagated calendar date labels, frequencies, and post-lag sample windows end-to-end across estimators, filters, forecasts, historical decompositions, and Tidy `Tables.jl` outputs, with frequency-aware forecast horizon stepping (`Daily`, `Weekly`, `Monthly`, `Quarterly`, `SemiAnnual`, `Yearly`).
  - Added a five-layer anti-overlap x-axis tick layout across pure-Julia static SVG (`render_svg`) and interactive HTML (`plot_result`), enforcing exact bounding-box pixel gaps, calendar-boundary snapping, multi-panel edge clamping, and slanted labels on nominal categorical axes.
  - Standardized all economic tables and `report()` summaries on two-tier fixed-decimal `0.0000` formatting (`_fmt`, unsigned zero, `<0.0001` p-values, `%.1f%` shares) while reserving scientific notation (`_fmt_diag`) strictly for solver convergence residuals and conditioning diagnostics, and added formatted `report()` tables for `SteadyStateKalman` and `unit_root_summary`.
- **Data Preprocessing, Frequency Alignment, Single and Multiple Imputation, and Kalman Simulation Smoothing (`#1119`, `#1125`)**:
  - Added symmetric 3-container data preprocessing and ergonomic pipelines (`DataTransform`, `subset_data`, `with_vars`, `keep_vars`, `rename_vars`, `encode_dummies`, `add_interactions`, `add_polynomials`, `bin_quantiles`, `collapse_panel`, `transform_within`, `balance_panel`, `expand_panel_grid`, `fill_panel_gaps`, `lag_panel`, `lead_panel`, `diff_panel`, `growth_rate`, `rolling_stat`, `winsorize_data`, `trim_data`, `detect_outliers`, `aggregate_frequency`, `disaggregate_frequency`, `align_data`, `inspect_ragged_edge`, and `Pair` calendar-window slicing).
  - Added missing-data diagnostics (`diagnose_missing`, `missing_pattern`, `test_mcar_little`), four-family single imputation (`impute_data`: curve/Kalman univariate, DFM/EM-PCA/GDFM/FHLZ factor, group/hot-deck/kNN/EM-MVN/PMM/MICE cross-sectional, and two-way nuclear-norm panel matrix completion with `tcode` `1..7` level-anchor reconstruction, `fill_edges=false` pre-inception safety, and discrete/positive domain preservation), Durbin–Koopman exact Kalman simulation smoothing (`kalman_simulation_smoother`), and Rubin's rules multiple imputation (`multiple_impute`, `pool_mi`, `test_wald_mi`) plus dedicated missingness and imputation visualizations.
- **Policy Counterfactual Suite Overhaul, ZLB LCP, and Modesty Diagnostics (`#1120`)**:
  - Extended sequence-space policy counterfactuals (`policy_causal_effects`, `policy_news_matrix`, `counterfactual_rule`, `optimal_policy`, `optimal_rule`, `constrained_opp`, `lucas_wedge_decomposition`, `test_modesty`, `test_spanning`, `forecast_sufficiency`) with direct v2 `SSJEconomySolution` (1-asset and 2-asset HANK), `DSGESolution`, `SVARModel`, `BVARPosterior`, `VECMModel`, and `LPModel` adapters, multi-period ZLB linear-complementarity and quadratic-programming floor solvers, Sims–Zha `:surprise` vs `:news` transformations, and additive multi-shock SSJ forecast-error variance accumulation.
- **Domain-Agnostic `@agent` / Rational Inattention DSL Bridges and First-Class `Economy` GE Keywords (`#1121`)**:
  - Added domain-agnostic `@agent` and `@information` lowering bridges across idiosyncratic, continuous-time HJB, Blanchard perpetual-youth OLG, lifecycle OLG, sovereign default, search-and-matching, and multi-block rational-inattention equilibrium architectures, and added first-class general-equilibrium keywords (`unknowns`, `targets`, `ge_shocks`, `exogenous`, `bounds`, `initial_guess`, `shock_rho`, `shock_sigma`) plus `NamedTuple`/`Dict` steady-state normalization directly on `Economy(...)`.
- **Bundled Empirical Benchmark Datasets and 193-Page Manual Overhaul (`#1122`, `#1123`)**:
  - Bundled six additional public-domain and `CC-BY-4.0` empirical benchmark datasets (20 dataset TOMLs / 23 `load_example` keys total, including FRB H.10/H.15 daily FX and yields, Census/BEA NSA macro series, Callaway–Sant'Anna county minimum wage, BLS NLS Young Women panel, Ludwig–Miller Head Start RDD, Census CBP/BEA/BLS county spatial cross-section, and BEA 2017/2022 + WIOD input-output accounts).
  - Upgraded all 181 narrative manual pages to visible first-block preparation with one shared named `@example <grp>` sandbox per page (`[NO_SETUP_BLOCK]`, `[FIRST_BLOCK_PREP]`), eliminated verbose `Pair{...}[...]` boilerplate (`[VERBOSE_PAIR]`), ensured visible `report(...)` output in every executable block, and paired all 130 embedded light/dark `PX` SVG figures across 80 figure-bearing pages with runnable `plot_result(...)` calls (`[PLOT_CALL]`).

---

## v2.1.4

Full-stack structural, empirical, compiler, and architecture release resolving 118 audited defects across all 11 package pillars (`#1108`–`#1114`), paired with a concrete non-parametric `Economy` and DSGE compiler overhaul (`#1116`), decoupled compiler dispatch firewalls, Julia 1.13 parallel pkgimage precompilation, and rebalanced CI shards.

- **Structural Solvers, OccBin, Perturbation, Estimation, Kalman, and DSL Compiler (`#1108`, `#1116`)**:
  - Updated `occbin_solve` to Guerrieri and Iacoviello (2015) sequential unanticipated multi-shock simulation by default (`anticipated = false`), checked structural-equation slackness before relaxing binding regimes, transformed `:log`-scaled OccBin bounds, and removed positive-bound clipping in heterogeneous-agent OccBin and IRFs.
  - Added state-expanded multi-lead `gensys`, `Float32`-aware QZ determinacy and rank tolerances, strict Blanchard–Kahn determinacy guards (`allow_indeterminate = false`) on higher-order perturbation and global PFI, VFI, and collocation solvers, and pre-damping convergence residuals in PFI and VFI.
  - Fixed representative-agent `SMC2` routing and terminal importance-weight resampling, deep-parameter DSGE-VAR MCMC sampling (`theta_draws`), `LPImpulseResponse` and `moments_vcov` forwarding in `IRFMatching`, bound-clamped `NaN` standard errors in `estimate_mode`, `kappa`-invariant Koopman–Durbin exact diffuse Kalman likelihoods, and truncated `JointPrior` log-normalizers.
  - Refactored `Economy` into a concrete non-parametric container (`isconcretetype(Economy) == true`) and `EconomySteadyState{T}`, flattened Auto-NSSS block tear solvers into closure-free top-level workspaces (`_SSTearWorkspace`, `_SSScalar1DWorkspace`), retired `_CompiledSpec.residual_fns` in favor of single-pass `O(n_y)` `TapeKernel` evaluation and zero-`to_expr` `_respec_from_ir` (84x faster residual passes and 30x faster MCMC/SMC parameter updates on Smets–Wouters 2007), and added thread-safe transient `TapeKernel` caches on `EquationBlock` and `AgentBlock`.
- **Causal Inference, Panel, Linear/IV, LDV, and GMM/SMM (`#1109`)**:
  - Replaced dense `O(N_0^3)` Borusyak–Jaravel–Spiess projection inverses with matrix-free Schur-complement conjugate-gradient FE and cluster standard errors, added first-step propensity and outcome influence terms in Callaway–Sant'Anna, Sun–Abraham, and LP-DiD, implemented Andrews–Roth–Pakes hybrid conditional least-favorable HonestDiD intervals, and adjusted two-way cluster degrees of freedom for nested fixed effects.
  - Replaced `N x N` projection matrices in `estimate_iv` and `estimate_heckman` with `O(n m k)` factorizations, aligned joint Wald `F`-statistics with `cov_type`, added genuine two-step and iterated `estimate_gmm` and `estimate_smm` weighting updates with boundary `NaN` standard errors, and added `:cluster` standard errors plus exact finite-difference discrete `{0, 1}` marginal effects across LDV and panel discrete-choice models.
- **Multivariate Time Series, PVAR, VECM, SVAR, BVAR, Factors, and Nowcasting (`#1110`)**:
  - Fixed centered two-step Windmeijer-aligned Panel VAR Hansen `J`-tests and common-sample MMSC criteria, corrected VECM reduced-rank parameter counts (`2 n r - r^2` plus trend terms), propagated Arias–Rubio-Ramirez–Waggoner (2018) importance weights into Bayesian IRF and FEVD quantiles and means, routed `identify_svar` dynamically through `SVAR_METHODS` with strict keyword validation, and enforced `T_eff > k` guards across VAR, BVAR, FAVAR, and DFM estimators.
- **Hypothesis Testing and Univariate Time Series (`#1111`)**:
  - Replaced coarse asymptotic Johansen, ADF, Phillips–Perron, and EDF critical-value and p-value approximations with MacKinnon, Haug, and Michelis (1999), MacKinnon (1994, 2010), and Marsaglia / Stephens continuous distribution routines, switched DF-GLS and Ng–Perron spectral density estimation to autoregressively detrended `s^2_AR` with Perron–Qu (2007) MAIC lag selection, corrected Zivot–Andrews, Narayan, and Andrews table values, and fixed ARIMA conditional-sum-of-squares location equivariance and Hessian covariance scaling.
- **Input-Output, `StatsAPI.vcov`, Reporting, Horizon Clarity, and Reproducibility (`#1112`)**:
  - Enforced Hawkins–Simon spectral-radius productivity checks (`rho(A) < 1`, `rho(B) < 1`), sparse `O(nnz)` linear solves across Baqaee–Farhi network routines, signed RAS and GRAS balancing guards, and complete multi-factor structural decomposition terms.
  - Implemented joint parameter covariance matrices for `ThresholdModel`, `STARModel`, `MSModel`, and `TVPVARPosterior` while throwing `ArgumentError` where cross-horizon covariances are not jointly estimated (`RDDResult`, `EventStudyLP`, `LPDiDResult`).
  - Clarified 0-based `H`-row impulse-response headers (`"H (h = 0..H-1)"`) and aligned horizon axes across `OccBinIRF`, `LPIVARBand`, `MultiBlockRISolution`, `PolicyCausalEffects`, `BaselinePath`, `PolicyForecast`, and direct-`h` `MIDASForecast`, fixed `reproduce()` and vector JLD2 bundle reconstruction, and refreshed `README.md` Quick Start outputs and light/dark SVG figures.
- **API Surface Hygiene, Compiler Firewalls, Precompile Diet, and CI (`#1113`)**:
  - Unexported 36 internal compiler, IR, and plumbing symbols from `MacroEconometricModels` (enforced via `api_lint.jl`), narrowed 222 unfiltered `catch` blocks to concrete exception types, converted `ZipFile` and `XLSX` bridges to zero-overwrite empty extension hooks, and added a weekly scheduled `.github/workflows/Coverage.yml` workflow.
  - Decoupled SVAR, DSGE, and optimizer union-inference hubs via dictionary dispatch firewalls, typed `Base.OncePerProcess{Any}` test-harness caches to skip eager `Base.promote_op` inference, balanced `src/precompile.jl` with Julia 1.13 parallel `JULIA_IMAGE_THREADS` pkgimage emission (cutting peak precompile RSS by more than 50% and accelerating `--unit` test shards by 7.2x), and rebalanced the four Ubuntu CI shards to within 1.05x wall-time parity.

---

## v2.1.3

Major empirical correctness and verification release addressing every verified issue surfaced across a complete audit of all non-structural empirical suites (`#1097`–`#1105`), paired with a six-pillar econometric test-rigor overhaul across time series, multivariate, regression, panel, hypothesis testing, causal inference, and input-output modules.

- **Core, Data, and Hypothesis Testing (`#1097`)**:
  - Fixed HAC long-run variance (`_long_run_variance`), `NaN`-safe moving-block bootstrap position centering (`_mbb_position_shifts`), panel validation/RESET edge cases, correlation-space scale invariance in Mardia normality and ARCH-LM tests, `q >= 1` / `lags >= 1` guards, and unit-root, cointegration, structural-break, EDF, and Granger test edge cases.
- **Univariate Time Series, Volatility, Nonlinear, and Cointegrating Regression (`#1098`, `#1099`)**:
  - Fixed filter, X-13, spectral, ARIMA/SARIMA/ARFIMA (including exact bit-for-bit `_arfima_dse` and `vcov` parity), Durbin–Koopman state-space (`predict_first=false`), and forecast-evaluation issues.
  - Fixed ARCH/GARCH/APARCH/FIGARCH/MIDAS, MGARCH, stochastic volatility (`SVModel` dynamic `coefnames` and posterior `rho`/`nu` draws), nested `ForwardDiff.Dual` Markov-switching filters, threshold/STAR, ARDL/NARDL/PMG, and FMOLS/CCR/DOLS cointegrating regressions.
- **Multivariate VAR, BVAR, VECM, SVAR, Non-Gaussian SVAR, Local Projections, Factors, FAVAR, and Nowcasting (`#1100`, `#1101`, `#1102`)**:
  - Fixed VAR, BVAR, MF-VAR, TVP-VAR, Quantile VAR (full `vcov`/`A0_se_list` with trailing `manifest`), VECM/SVEC (`trend` propagation), and full-sample historical decomposition window alignment.
  - Fixed Arias (2018) importance weights, Giacomini–Kitagawa (2021) robust Bayes narrative bounds, custom `Q` orthogonality, `joint_band` quadratic loss, `:a_model` GMM-LR chart singularities, and eliminated nested `ForwardDiff.Dual{Dual}` overhead in non-Gaussian SVAR Hessians (2×–2.5× test speedups).
  - Fixed Local Projections column-norm Gram equilibration (scale equivariance under nonzero intercepts), `StructuralLP` `h = 0` impact and HD final-window alignment, cross-horizon HAC cumulative IRF standard errors, block-wild bootstrap for `MA(h)` residuals, and state-LP score-HAC Wald size.
  - Fixed static/dynamic/GDFM/QFM factor models, FAVAR/QFAVAR (`lambda_y_draws` raw-unit draw-by-draw Bayesian panel IRF mapping, QFAVAR `AbstractArray` views, wild-bootstrap constancy null), and nowcasting news/bridge models.
- **Regression, LDV, Panel, Panel VAR, Causal Inference, GMM/SMM, Nonparametric, and Input-Output (`#1103`, `#1104`)**:
  - Fixed linear/IV/Kleibergen–Paap/Anderson–Rubin/quantile/robust/3SLS (whitened-QR) and LDV estimators (Tobit/truncated-regression CDF cancellation via 4th-order midpoint Taylor expansion, converged IRLS weights in panel Probit).
  - Fixed Pedroni (1999) Table 2 off-by-one moment indexing, LLC/Hadri HAC prewhitening, pooled 4th-moment Modified Wald calibration, RE-IV rank guards, PVAR collapsed GMM + PCA instrument scaling, and a concurrent `BitVector` race in PVAR bootstrap.
  - Fixed staggered DiD, RDD, GMM scale-relative ridge floors, SMM safe finite-difference Jacobians, nonparametric binscatter/kernel/LOWESS, classical IO/Ghosh price/hypothetical extraction/RAS/GRAS/KWW MRIO, Baqaee–Farhi network wedges/misallocation, and claims-vs-code parity across `README.md` and manual documentation.
- **CI Optimization**:
  - Disabled `--code-coverage=user` instrumentation on GitHub Actions runners (`coverage: false`) and Codecov PR bot comments (`codecov.yml`) to keep CI fast and lean, delegating LCOV coverage uploads externally for tagged releases.

---

## v2.1.2

Patch release delivering a pure-`SymExpr` symbolic Auto-NSSS steady-state planner and SCC algebraic tearing engine, cached `CompiledSSPlan` execution with domain-aware multi-start block solvers, and QZ work-threshold gating with reduced `Distributed` overhead in `determinacy_region` (`#1093`–`#1095`).

- **Pure-`SymExpr` Symbolic Auto-NSSS Planner, Closed-Form SSA Peeling, AST Domain Inference, and SCC Algebraic Tearing (`#1094`)**:
  - Added `src/structural/dsl/ss_symbolic.jl` (zero new dependencies, zero `Core.eval` or `Base.invokelatest` calls) implementing steady-state canonicalization, fixed-point algebraic simplification with ratio, power, and Calvo factoring plus guarded nonzero-factor cancellation, and iterative closed-form SSA peeling with baseline-zero, reciprocal, and `0/free` guards.
  - Added Dulmage–Mendelsohn SCC-bounded monomial elimination, AST domain inference (`:free`, `:positive`, `:unit`), single-pass CSC `:linear_block` and homogeneous-zero detection, and greedy causal tearing for coupled nonlinear SCCs.
- **Cached `CompiledSSPlan` Execution and Domain-Aware Multi-Start Block Solvers (`#1095`)**:
  - Added a thread-safe atomic-plus-lock `_SSPlanCache` on `CompiledEconomy` shared across `update_params` and `_economy_with_params`, in-place Dual-safe `_eval_ssa_tape!`, and fast cached block execution (`:closed_form_tape`, homogeneous-zero shortcut, parametric CSC `:linear_block`, `:scalar_1d`, `:torn_nonlinear`).
  - Added sparse-colored transformed `ForwardDiff` Jacobians, row-equilibrated backtracking damped Newton and stacked-QR Marquardt Levenberg–Marquardt solvers, live tear-plus-slave domain guards, and mandatory original `ce.kernel` validation (with Jacobian-scaled IEEE-754 acceptance for stiff equations), delivering 9/9 canonical DSGE Auto-NSSS convergence (8×–112× speedups; sub-millisecond solves on medium-scale nonlinear models; `< 0.2 s` cold compile on 230–428 equation models).
- **QZ Work-Threshold Gating for `parallel=:auto` and Reduced `Distributed` Overhead in `determinacy_region` (`#1093`)**:
  - Added `auto_distributed::Bool=true` on `_resolve_parallel_backend` and a work-size guard `n1 * n2 * n_endog^3 >= 1.2e7` in `determinacy_region`, routing small parameter grids to `:threads` while keeping large sweeps and explicit `parallel=:distributed` or `workers=...` calls on worker processes.
  - Forwarded coordinator-side `pre_coloring` to workers and consolidated the `use_kernel_fast` distributed dispatch to one chunk per worker (`min(length(wpids), n_total)`).

---

## v2.1.1

Patch release delivering DSGE solver performance fixes, hybrid-CPU QZ thread capping, zero-churn `SMC` likelihood slot reuse, `_should_thread()` scratch-pool gating with compressed `SMC2` workspaces, an optional zero-core-dependency `Distributed` multi-process extension, OpenBLAS, threading, and worker tuning documentation, and dependency and workflow maintenance (`#1040`, `#1083`–`#1091`).

- **Post-Elimination `sparse=:auto` Gating and Scaled QZ Residual Certification (`#1083`, `#1084`)**:
  - Gated `_should_use_sparse_klein` (`sparse=:auto`) on the post-elimination dynamic Sims QZ pencil dimension `n_d + n_fwd >= 600` (with structural density `<= 0.05`) instead of raw `n >= 400`, eliminating ~410 ms / 4.2× failed Newton-GMRES fallback overhead on large static-heavy models while keeping explicit `sparse=true` available at any size (`#1083`).
  - Scaled QZ and undetermined-coefficients residual checks in `solve(spec; method=:gensys)` and `perturbation_solver` by Jacobian norm `scale = max(‖f_0‖∞, ‖f_1‖∞, ‖f_lead‖∞, 1)`, eliminating false 10,000-iteration UC fallbacks on large-Jacobian determinate models (`#1084`).
- **Fast Indeterminate `:gensys` and Zero-Redundancy `determinacy_region` (`#1085`)**:
  - Gated the 10,000-iteration `_solve_undetermined_coefficients` fallback in `solve(spec; method=:gensys)` and `perturbation_solver` strictly on determinate (`eu == [1, 1]`) non-certified solves, eliminating allocation and runtime spikes on indeterminate (`eu == [1, 0]`) equilibria.
  - Added an `eu`-only companion-QZ path (`_solve_qz_eu_only`), direct steady-state reuse when `‖F(y_ss; θ_new)‖∞ <= tol` (with warm-start fallback otherwise), and precomputed sparse column coloring in `determinacy_region`, delivering >40× faster grids with bit-identical `verdict` and `eu` outputs.
- **Hybrid-CPU QZ Thread Cap and Zero-Churn `SMC` `PartitionedLikelihood` Slot Reuse (`#1086`)**:
  - Added optional `max_threads` capping to `_parallel_for` and process-cached `_default_qz_threads()` (`Base.OncePerProcess`, defaulting to `hw.perflevel0.physicalcpu` performance-core count on hybrid Apple Silicon and tunable via `ENV["MEM_QZ_MAX_THREADS"]`), applied to LAPACK-QZ-heavy loops (`RWMH`, `HMC`, `NUTS`, `SMC`, `SMC2`, `determinacy_region`) while keeping full `Threads.nthreads()` on pure-Julia, BVAR, heterogeneous-agent, PFI, and perfect-foresight loops.
  - Threaded stable worker slot `w ∈ 1:nw` through `SMC` (`estimate(prob, SMC())`, `_smc_from_likelihood`, `_smc_mutation!`, `_smc_mutation_grad!`) via `_SlottedLikelihood`, eliminating per-stage `task_local_storage()` `_PartitionCache` churn while preserving bit-identical `1T == NT` `Xoshiro` sub-seeding.
- **Optional `MacroEconometricModelsDistributedExt` Multi-Process Extension (`#1088`)**:
  - Registered `Distributed` (Julia stdlib) strictly in `[weakdeps]` and `[extensions]` (`MacroEconometricModelsDistributedExt`) with zero core `[deps]` or load-time overhead when `Distributed` is not imported.
  - Added internal `_parallel_map_backend` and persistent per-worker session hooks plus `parallel::Symbol=:threads` (`:threads`, `:distributed`, `:auto`) and `workers::Union{Nothing,AbstractVector{Int}}=nothing` on `estimate(prob, RWMH/HMC/NUTS/SMC/SMC2)` and `determinacy_region`, initializing compiled problems and `PartitionedLikelihood` caches once per worker under `BLAS.set_num_threads(1)` and preserving bit-identical `1T == NT == NW` posterior draws.
- **OpenBLAS, Threading, and Distributed Tuning Documentation (`#1087`)**:
  - Expanded [Installation](@ref installation) with hybrid performance-core `OPENBLAS_NUM_THREADS` limits, workload-dependent `Threads` scaling (`MEM_QZ_MAX_THREADS`), explicit `BLAS.set_num_threads(1)` user-loop guard patterns, `Distributed` worker RAM budgeting, and optional `AppleAccelerate.jl` notes, cross-linked from [Sequential Monte Carlo Estimation](@ref sequential_monte_carlo) and [First-Order Linear Perturbation](@ref first_order_perturbation).
- **Scoped Parallel-Region Scratch-Pool Gating and Compressed `SMC2` Workspaces (`#1091`)**:
  - Gated per-worker scratch-pool and `PartitionedLikelihood` slot allocations by `_should_thread(...)` across `_estimate_economy_smc2`, `SMC`, `RWMH`, `estimate_smc2`, BVAR `_sample_direct`, `DSGEVAR`, particle `smoother`, `conditional_forecast`, `tv_gdfm`, threshold bootstrap, perfect foresight, and heterogeneous-agent solvers so nested `_IN_PARALLEL_REGION => true` callers allocate a single scratch pool instead of `T` copies.
  - Enabled `compressed=true` and `T_obs=0` on `_estimate_economy_smc2` `PFWorkspace` allocations, cutting order-3 Kronecker particle-filter scratch RAM by ~6× and omitting unused trajectory buffers.
- **Compatibility and CI Maintenance (`#1040`, `#1089`, `#1090`)**:
  - Widened `SHA` `[compat]` to `"0.7, 1"` and updated GitHub Actions workflows (`actions/cache@v6` in `Docs.yml`, `actions/checkout@v7` in `Zenodo.yml`).

---

## v2.1.0

Minor feature release completing the post-`v2.0.0` structural macroeconomics roadmap (`#1007`:
`#1003`, `#1004`, `#1005`, `#1006`, `#1030`) together with a comprehensive 32-issue numerical
correctness, algorithmic, and performance overhaul spanning DSGE solvers, global projection and VFI,
Bayesian estimation, heterogeneous-agent economies, continuous-time HJB-KFE, DCEGM, Kalman and FFBS
filtering, multivariate volatility, BVAR, and time-series filters (`#1051`–`#1082`).

- **Epstein–Zin Recursive Preferences, Sparse Order-3 Perturbation, and Macro-Finance (`#1003`, correctness fix)**:
  - Added `@optimize recursive=EpsteinZin` and inline certainty-equivalent lifting with smooth
    overflow-free `expm1_div` bytecode support.
  - Upgraded sparse 2nd- and 3rd-order perturbation with the exact `f_c + f_f * G_state` higher-order
    chain rule, correcting forward-state third-order `hσσx`/`gσσx` contractions to fourth-order
    Taylor accuracy.
  - Added `stochastic_steady_state` (`StochasticSteadyState`), risky-steady-state IRFs, and
    `asset_pricing_moments` (`AssetPricingMoments`), alongside macro-finance presets
    (`Presets.caldara_ez_rbc`, `Presets.bansal_yaron_2004`, `Presets.rudebusch_swanson_2012`,
    `Presets.basu_bundick_2017`). See
    [Recursive Preference Perturbation](@ref epstein_zin_perturbation).
- **Sticky Information Exact MA(∞) Solver (`#1004`)**:
  - Added `StickyInfo`, `StickyInfoSolution`, `solve_sticky_info` (Meyer-Gohde 2010 exact moving-average
    solver), CSE-deduplicated O(J) `lower_sticky_truncation`, `autocovariance`, and frequency-domain
    `whittle_loglikelihood`, plus `Presets.mankiw_reis_2002`, `Presets.mankiw_reis_2007`, and
    `Presets.trabandt_2007`. See [Sticky-Information Dynamics](@ref sticky_information).
- **General-Equilibrium Rational Inattention, Dispersed Information, HANK-RI, and DCEGM-RI (`#1030`)**:
  - Added multivariate GE Rational Inattention (`GERISolution`, `solve_ge_ri`), exogenous dispersed
    information (`DispersedInfo`, `DispersedInfoSolution`, `solve_dispersed_info`), endogenous-gain
    HANK-RI in `SSJ`, and dynamic discrete-choice rational inattention (`DCEGM-RI`), plus
    `Presets.mackowiak_wiederholt_2015`, `Presets.afrouzi_yang_2021`, `Presets.woodford_2003`, and
    `Presets.hank_ri`. See [Dispersed-Information Equilibrium](@ref dispersed_information).
- **Search and Matching Labor Markets: Modular DMP and HANK-SAM (`#1005`)**:
  - Added modular DMP and NK-SAM `EquationBlock` constructors (`cobb_douglas_matching_block`,
    `drw_matching_block`, `check_matching_probabilities`, `dmp_labor_flow_block`,
    `dmp_job_creation_block`, `nash_wage_block`, `hall_wage_norm_block`,
    `gertler_trigari_wage_block`, `cet_alternating_offer_wage_block`).
  - Extended `@agent` and fake-news `SSJ` with aggregate-driven endogenous Markov transitions
    (`AbstractEndogenousProcess`, `TwoStateEmployment`, `MarkovTransition`, `evaluate_transition`,
    `EndogenousMarkovHAAgentBlock`) and presets (`Presets.dmp_shimer_2005`,
    `Presets.dmp_hagedorn_manovskii_2008`, `Presets.cet_2016_sam`, `Presets.hank_sam_gkn`). See
    [Labor Search Economies](@ref search_matching_labor).
- **Open-World Sovereign Default and Endogenous Bond Pricing (`#1006`)**:
  - Implemented `EndogenousPricingBlock <: AbstractBlock` strictly as an open-world plug-in with
    four Markov-perfect equilibrium backends (`:discrete`, `:interpolated`, `:chatterjee_eyigungor`,
    `:taste_shocks`), modular default output costs (`ArellanoCost`, `QuadraticCost`,
    `ProportionalCost`, `CallableDefaultCost`), risk-neutral and risk-averse lenders
    (`RiskNeutralLender`, `RiskAverseLender`), thread-invariant simulation, `sovereign_moments`,
    `debt_laffer_curve`, `default_event_study`, and presets (`Presets.arellano_2008`,
    `Presets.hatchondo_martinez_2009`, `Presets.chatterjee_eyigungor_2012`). See
    [Sovereign Default Pricing](@ref sovereign_default).
- **DSGE Solver Correctness, Performance, and Perfect-Foresight Overhaul (`#1051`–`#1058`, correctness fix)**:
  - **Dulmage–Mendelsohn Block-Triangular `steady_state` (`#1051`)**: Added fast 1-step sparse-LU
    affine detection, two-probe steady-state cancellation pruning, and bottom-up paired Tarjan SCC
    decomposition with 1D safeguarded Newton, log-space Newton, bisection, and automatic
    domain-preserving transforms for medium-to-large nonlinear models without `@steady_state` or
    `initial_guess`.
  - **Compiled Sparse-Colored Linearization and `PartitionedLikelihood` (`#1052`)**: Routed
    `_linearize_with_lead`, `_dsge_jacobian`, and `_dsge_jacobian_shocks` directly through compiled
    `TapeKernel` with joint greedy column coloring, automatically invalidated `spec.compiled` on
    regime mutation, and recovered `PartitionedLikelihood` unit-shock impacts via `sol.impact / L_eps`.
  - **Static Elimination, Single Real QZ, and Symmetric Compressed Perturbation (`#1053`)**:
    Replaced the dual `2n × 2n` complex companion QZ and `(n + k)` real QZ with pivoted QR
    static-variable elimination and a single real QZ on the reduced Sims canonical pencil;
    compressed Order-2 and Order-3 Kamenik Sylvester solves onto the symmetric pure-state subspace
    with factor reuse and analytic `lu(f_c_eff)` shock-block recovery.
  - **QZ Certification First and Preconditioned Anti-Hang Sparse Klein (`#1054`, `#1055`)**:
    Skipped the unconditional 10,000-iteration undetermined-coefficients loop whenever QZ already
    certifies; upgraded `_newton_solvent` with lagged-column restriction, left LU preconditioning,
    and silent stagnation and matvec-budget guards so unit-root and deep-lag sparse models never hang.
  - **Explicit Complementarity Pairing, Compiled PF Pipeline, and Boundary/Homotopy Support
    (`#1056`–`#1058`)**: Carried explicit `target_eq` pairing and Jacobian sign orientation into
    `_projected_newton_pf` and `PATHExt`, guarded projected-Newton line search against
    `DomainError`, unified non-convergence reporting, routed `perfect_foresight` and `MadNLP` PF
    through compile-time `ce.sparsity`, single-pass `TapeKernel` AD, direct UMFPACK sparse LU with
    symbolic reuse (`n ≥ 40`), and cached `jtprod!`, and added `initial_state`, `terminal_state`,
    `initial_path`, `warm_start`, and adaptive `homotopy` continuation.
- **Global DSGE Solvers: Jensen Residual Integration, AD/GMRES Collocation, and VFI/PFI Fixes (`#1059`–`#1062`, correctness fix)**:
  - Fixed Jensen's inequality residual integration and shock timing across collocation, PFI,
    `max_euler_error`, and `simulate`/`irf(::ProjectionSolution)` (`#1061`).
  - Replaced global FD collocation Jacobians with per-node `TapeKernel` sparse-colored AD chain-rule
    blocks, added matrix-free preconditioned GMRES (`n_residuals > 500`), removed the blind uphill
    Newton step, and upgraded Anderson acceleration to safeguarded thin-QR (`#1062`).
  - Pre-factored Chebyshev bases once, eliminated per-node and splat allocations, implemented genuine
    linearized Howard steps in PFI, fixed post-shock `(k_{t-1}, a_t)` VFI transition timing and
    scale-aware `state_bounds`, and added opt-in `monotone=false` and BLAS/Howard speedups in HA
    `individual_vfi` (`#1059`, `#1060`).
- **Reverse-Mode Kalman/RE Adjoints, Pure-Julia HMC/NUTS, Nonlinear Filters, and DSGE Estimation Overhaul (`#1063`–`#1067`, `#1072`, correctness fix)**:
  - Added exact O(1)-in-d reverse-mode Kalman and implicit RE adjoints (`kalman_loglik_gradient`),
    pure-Julia zero-dependency `HMC` and `NUTS` samplers (`estimate(prob, NUTS())`, `method=:nuts/:hmc`),
    and four nonlinear DSGE filters: `InversionFilter` (`inversion_filter_loglik`),
    `QuadraticKalmanFilter` (`quadratic_kalman_loglik`), `CubicKalmanFilter` (`cubic_kalman_loglik`),
    and `TemperedParticleFilter` (`tempered_particle_filter_loglik`), plus compressed symmetric
    Kronecker particle-filter buffers, gradient-based SMC mutation (`:mala`, `:hmc`), and 1st-order
    Kalman Stage-1 delayed acceptance for `SMC2` (`#1064`).
  - Fixed `smoother(::DSGESolution, ...)` double steady-state subtraction and upgraded to the exact
    Durbin–Koopman disturbance smoother (`#1065`, `#1072`); added HAC Newey–West GMM weighting,
    scale-invariant sandwich VCV, and valid χ² `J`-tests; preserved `ForwardDiff.Dual` in `SMM`;
    guarded `_bridge_sampling_ml` on `:smc2`; and wired single-Schur Bartels–Stewart AD
    Lyapunov/Sylvester solves, minimal-state Kalman reduction, lock-free `PartitionedLikelihood`,
    partition-aligned SMC blocks, and HA `HetBlock` SSJ Jacobian caching (`#1063`, `#1065`–`#1067`).
- **Heterogeneous-Agent, Continuous-Time HJB-KFE, and DCEGM Correctness and Performance (`#1068`–`#1071`, `#1075`–`#1077`, correctness fix)**:
  - **HA Core, SSJ, Rational-Expectations Reiter, and Krusell–Smith (`#1068`–`#1071`)**: Added
    O(nnz+N) pinned sparse-LU `_stationary_dist_young`, zero-alloc `_young_push!`, Brent steady state,
    and deduplicated multi-output `HetBlock` fake-news Jacobians; fixed Euler after-tax `gross_R` and
    `r_{t+1}` timing, removed silent Ho-Kalman eigenvalue rescaling in `_ssj_realize`, and upgraded
    two-asset SSJ to genuine `(K, r_b)` GE; rewrote `_reiter_linearize` to genuine
    rational-expectations QZ with zero impact jump on predetermined `K` and full aggregate
    observables; switched Krusell–Smith default to `:tfp`, added 2nd-order non-uniform Lagrange
    derivatives and Fella/Iskhakov upper envelope to two-asset EGM, and replaced myopic Huggett and
    two-asset KS with PLM-conditioned forward-looking policies.
  - **Rational-Expectations Winberry (`#1075`)**: Rewrote `_winberry_linearize` to genuine QZ
    rational-expectations closure with zero redundant `K` state, added explicit borrowing-constraint
    point-mass atoms (`winberry_moments_with_atom`, `point_mass=true`), and replaced FD Newton re-fits
    with QR-whitened analytic Fisher-information derivatives.
  - **Continuous-Time HJB-KFE and DCEGM (`#1076`, `#1077`)**: Fixed two-asset CT KFE mass-vs-density
    double-weighting, upgraded `ct_two_asset_ge` to damped Broyden plus nested Brent, added arbitrary
    `n_y >= 2` Poisson income generators and O(T) continuous-time fake-news `MitBlock(::CTAiyagari)`;
    fixed DCEGM stationary assets (`dcegm_choice_probabilities`), selection-adjusted `labor=:measured`,
    finite-horizon DCEGM-RI, genuine forward-distribution `dcegm_mit`, upper-envelope endpoint
    discontinuities, linear upper extrapolation, and joint value and policy convergence with Anderson
    acceleration.
- **Kalman, FFBS, SV Leverage, TVP-VAR, ARIMA, MGARCH, BVAR, and Core/Filter Performance (`#1072`–`#1074`, `#1078`–`#1082`, correctness fix)**:
  - Upgraded FAVAR FFBS (`p ≥ 2` exact Durbin–Koopman and Jungbacker–Koopman diagonal-`H` collapse)
    and SV leverage FFBS (exact Omori–Chib–Shephard–Nakajima 2007 10-component bivariate mixture) (`#1072`).
  - Generalized core Kalman to `ForwardDiff.Dual`, added diagonal-`H` Koopman–Durbin sequential fast
    path and Riccati freeze, Cholesky RTS smoother, in-place Householder Van Dooren DARE, O(n·r)
    Chandrasekhar ARMA log-likelihood, O(1) Schur-complement `forecast(::StateSpaceModel, h)`,
    pre-allocated Cholesky/Joseph TVP-VAR FFBS, single-Cholesky AD L-BFGS MGARCH DCC/BEKK, and
    inversion-free Cholesky BVAR Inverse-Wishart sampling (`#1073`, `#1074`, `#1078`, `#1080`, `#1082`).
  - Added sovereign-default Howard caching, sticky-info in-place Riccati and `k_eff`, analytical RI
    `logdet_barrier` gradients, thread-safe read-only prepared counterfactual projections, single-pass
    `_lrv_accumulate`, cached dogleg QR, O(T)-memory pentadiagonal boosted-HP eigenvalues, and O(nk)
    prefix-sum Hansen threshold bootstrap (`#1079`–`#1081`).
- **Documentation, Bibliography, and Release Hygiene**:
  - Added five single-theme structural manual chapters, 30 bibliography entries, 18 `type_refs`
    mappings, and 9 `refs()` dispatches; stripped the GitHub-collapsed `Quick Start` section from
    the Zenodo HTML description; aligned `test/ext` CI precompilation with `--check-bounds=yes`;
    and wired all new API modules into `docs/src/api/structural.md`.

---

## v2.0.1

Patch release fixing standalone binary asset relocation, Bayesian VAR `central=` keyword handling,
multi-block structural parameter updates, `Economy` display reporting, and multi-threaded cache
synchronization (`#1044`–`#1048`).

- **Relocated Standalone Binary Assets (`#1044`)**: `_data_dir()` honors `MEMS_DATA_DIR` before
  falling back to `pkgdir(@__MODULE__)`, and plotting asset resolution (`_D3_SOURCE_CACHE`,
  `_plot_fonts_dir()`, `_plot_xdg_dir()`) routes through `_plot_assets_dir()` checking
  `MEMS_ASSETS_DIR`, live `pkgdir(@__MODULE__)`, and `dirname(@__DIR__)`.
- **Bayesian VAR `central=` Support (`#1045`, correctness fix)**: `irf`, `fevd`, `generalized_fevd`,
  `historical_decomposition`, `forecast`, and `conditional_forecast` on `BVARPosterior` (plus
  `irf` and `fevd` on `BayesianSetIdentifiedSVAR`) accept `central=:mean|:median` directly instead
  of silently swallowing `central=` in variadic `kwargs...`, while preserving `point_estimate=`
  compatibility and rejecting conflicting arguments.
- **Multi-Block Structural Parameter Updates (`#1046`)**: Fixed `_block_with_params(::EquationBlock, ...)`
  and `_economy_with_params(::Economy, ...)` to invoke the keyword constructors of `BlockIR` and
  `EconomyIR` with canonical fields and propagate updated block IRs cleanly.
- **Publication `Economy` Display (`#1047`)**: Replaced raw `Base.show_default` output on `Economy`
  with a deterministic tri-backend (`:text`, `:latex`, `:html`) `report(io, ::Economy)` table and
  concise `Base.show(io, ::Economy)`.
- **Thread-Safe Caches and Export Hygiene (`#1048`)**: Protected `_BUBBLE_CV_CACHE` and
  `_WRIGHT_NULL_CACHE` with `Base.Lockable`, migrated `_SKEWT_TABLE_CACHE` to `Base.OncePerProcess`,
  removed the duplicate `test_granger` export in `src/exports.jl`, and added Gate 9 to
  `test/harness/api_lint.jl`.

---

## v2.0.0

Major architectural, DSL, API, test, and documentation overhaul (`#996`), elevating the package
to **Julia 1.13+**, a clean **11-pillar source and test layout**, a **zero-`[weakdeps]` core
solver guarantee**, a **domain-agnostic equilibrium DSL and compiler**, a **100% verb-first API
grammar**, **isolated multi-process testing**, and a **single-theme AEA econometric manual with 11-pillar
API reference**. Breaking changes from `v1.x` are documented in full in
[Release v2.0.0 Migration Guide](@ref migration_v2) and
[Structural v2.0.0 Migration Cookbook](@ref dsge_migration_v2).

**Julia 1.13+ Modernization, Concurrency & Zero-Weakdep Core (`#986`–`#995`)**

- **Minimum Julia `1.13` & Native Primitives**: Raised `[compat] julia = "1.13"`, adopted
  `Base.ScopedValues` for nested-parallelism (`_IN_PARALLEL_REGION`) and structured logging
  guards, `:greedy` dynamic work-stealing with thread-count-invariant `Xoshiro` sub-seeding
  (`1T == NT`), `Base.OncePerProcess` and `Base.Lockable` caches, and Julia `public` contract
  declarations (`MacroEconometricModels.serial_fields`, `MacroEconometricModels.serial_construct`,
  `MacroEconometricModels.X13`).
- **Zero-`[weakdeps]` Core Solver Guarantee**: Built-in pure-Julia Powell Dogleg trust-region
  steady-state solver (`_dogleg_solve` with OpenBLAS column-pivoted QR) and modular
  `MadNLPCore` (`0.12+`) + `SuiteSparse` `UmfpackSolver` ensure every core econometric and
  structural solver runs out of the box with zero optional weak dependencies installed.
  `NonlinearSolve`, `JuMP` + `Ipopt`, `JuMP` + `PATHSolver`, `XLSX`, and `ZipFile` live
  strictly in `[weakdeps]` + `ext/`.

**11-Pillar Architecture, Math Kernels, Serialization v2 & Infrastructure (`#994`, `#1008`–`#1012`)**

- **11-Pillar `src/` Taxonomy**: Reorganized `src/` into 11 domain pillars: `core`, `math`,
  `data`, `timeseries`, `multivariate`, `regression`, `teststat`, `structural`, `io`,
  `reporting`, and `plotting`, with centralized `src/exports.jl` and explicit cross-pillar
  include ordering.
- **Unified `src/math/` Kernels**: Consolidated pure-Julia Kalman filter/RTS smoother, Dogleg
  nonlinear root-finder, `Optim` facade, Gauss–Hermite/Gauss–Legendre quadrature, HAC/LRV
  estimators, and rational-inattention linear algebra.
- **JLD2 Serialization Format v2 & `ReproManifest` v2**: Upgraded `save_model`/`load_model` to
  `SERIALIZATION_FORMAT_VERSION = 2` with per-payload SHA-256 digests and `ReproManifest` v2
  provenance metadata; standardized symmetric `report([io], x)` across `:text`, `:latex`, and
  `:html` alongside universal `Tables.jl` sources.

**Unified Verb-First API Grammar & Breaking Removals (`#993`, `#1012`, `#1023`–`#1028`)**

- **Verb-First Naming Across All Action Families**: Standardized estimation (`estimate_*`),
  identification (`identify_*`), selection (`select_*`), hypothesis testing (`test_*`),
  time-series filtering (`filter_*`), panel models (`estimate_panel_*`), count regression
  (`estimate_negbin`), simulators (`dgp_*`), and input-output operations (`io_*`).
- **Pure Generic Post-Estimation Dispatch**: Replaced model-prefixed post-estimation wrappers
  with multiple-dispatch generics `irf`, `fevd`, `historical_decomposition`, `forecast`, and
  `nowcast`, standardized lowercase `Symbol` option tokens and canonical keyword names (`alpha`,
  `lags`, `horizon`, `reps`, `rng`, `cov_type`, `max_iter`, `tol`), and removed deprecated
  `v1.x` aliases (see [Upgrading to v2.0.0](@ref migration_v2)).

**Domain-Agnostic Structural Macro DSL, Compiler & Empirical Layer (`#997`–`#1002`, `#1031`)**

- **Dual-Surface Grammar & Zero-`eval` Compiler**: Replaced the legacy v1 `@dsge` / `ModelSpec`
  pipeline with `@block`, `@model`, `@agent`, and `Economy` DAG composition, symbolic auto-FOCs
  via `@optimize`, mathematical expectations (`𝔼[...]`), complementarity (`⟂`), pre-GE
  information structures (`FullInformation`, `Shannon`, `StickyInformation`,
  `CognitiveDiscounting`, `NoisyChannel`), open capability traits (`has_capability`), and
  closure-free `TapeKernel` / `PackedKernel` bytecode lowering.
- **Typed Solvers, `Presets` Library & Orthogonal Empirical Layer**: Unified `steady_state`,
  `solve`, and `transition` across perturbation, global, constrained, OccBin, HA (SSJ, Reiter,
  Krusell–Smith, DCEGM, Winberry), OLG, continuous-time HJB–KFE, and Rational Inattention
  models; shipped canonical archetypes in `MacroEconometricModels.Presets`; and introduced
  orthogonal `@observe`, `@priors`, and `EstimationProblem` workflows (see
  [v1 to v2 Migration Cookbook](@ref dsge_migration_v2)).

**Isolated Multi-Process Test Architecture (`#1018`–`#1022`)**

- Migrated the entire test suite to `ParallelTestRunner.jl` per-file sandboxed workers mirroring
  all 11 `src/` pillars across `:unit`, `:integration`, and `:slow` tiers, backed by a shared
  synthetic fixture library and automated `testrule.md` hygiene lint (`hygiene_lint.jl`).

**Documentation Manual, Theme, Build Pipeline & Audit Fixes (`#1013`–`#1017`, `#1032`–`#1039`)**

- **53-Page Manual & 11-Pillar API Reference**: Rewrote the documentation into Parts I–IX
  aligned with the 11 pillars, replaced legacy API files with a 1-to-1 11-pillar API reference
  (`Private = false` on 100% of `@autodocs` plus explicit `public` sections), and completed a
  site-wide docstring constitution sweep across all `src/` pillars (`docs/lint_docs.jl --strict`
  = `0` violations).
- **Minimalist C1 Theme, Native `PX` SVGs & Content-Addressed Cache**: Replaced inline D3 plots
  with lossless light/dark pure-Julia `PX` SVGs (`< 3 MB` total), shipped a WCAG 2.1 AA/AAA
  CSS-variable light/dark theme (`< 250` lines, zero `!important`), added `docs/build_cache.jl`
  parallel incremental caching (`< 90 s` cold, `< 20 s` incremental), and restored automated
  `Docs.yml` CI verification.
- **Plotting Engine/Domain Audit & Structural LP Bootstrap Fixes (`#1032`–`#1039`)**: Hardened
  all 12 D3 `showTip` tooltips with `escHtml`, JSON-escaped keys/string literals, and normalized
  control whitespace in SVG `<text>` (`#1039`); added per-panel SVG `<clipPath>` guards and
  histogram KDE/`:x` reference-line domains (`#1032`); fixed near-zero/tight-baseline/scientific
  ticks, tick density, and integer bar categories (`#1033`); added wrapped plot-box-centered
  panel titles and rotated y-label overflow guards (`#1034`); overhauled heatmaps (conditional
  missing swatch, compact aspect ratios, row striding, discrete `DeterminacyMap`, dark
  sequential LUT, `#1035`); unified mixed multi-panel frames, 4-sided `:box` inward ticks,
  figure/per-column legend deduplication, dark-mode title contrast, and stacked-area gridline
  z-order (`#1036`); eliminated literal `NaN` and raw snake_case tokens across domain plotters
  (`#1037`); and replaced `estimate_structural_lp`'s raw-`Y` moving-block splice with a
  dependence-preserving VAR residual sieve/wild bootstrap excluding failed draws from quantiles
  (`#1038`).

---

## v1.1.5

Static publication-quality plot export, plot-design overhaul, unified estimation reporting, and
typed diagnostic hardening release (closes `#954`–`#985`), adding pure-Julia SVG and
self-contained PNG/PDF export pipelines, a domain-adaptive publication plot theme with 26 new
`plot_result` dispatches, tri-backend estimation report parity across all model families, and a
complete `MacroModelError` diagnostic hierarchy with automated lint gates.

**Static Plot Export (`#954`–`#962`)**

- **Pure-Julia Scene IR, Font Metrics & SVG 1.1 Renderer (`#954`–`#957`)**: Added
  `resvg_jll` (`0.48`, MIT/Apache-2.0), `svg2pdf_jll` (`0.10`, MIT), and vendored DejaVu Sans
  fonts (`src/plotting/assets/fonts/`, Bitstream Vera / Public Domain; uncompressed footprint
  ~10.7 MB macOS ARM64 / ~16.8 MB Linux x64 / ~23.3 MB Windows x64, GPL-3.0-only compatible). Introduced an immutable scene IR
  (`_FigureSpec` and 12 `_PanelSpec` subtypes), bundled glyph metrics, pure-Julia SVG 1.1
  renderers for all 12 panel primitives, and a multi-panel grid composer (`render_svg`).
- **Self-Contained PNG/PDF Export, Extension-Aware `save_plot` & Rich MIME (`#958`–`#961`)**:
  Exported `render_svg`, `render_png` (via `resvg_jll` with RFC 2083 `pHYs` DPI metadata), and
  `render_pdf` (via `svg2pdf_jll` vector PDF output). Extended `save_plot` to dispatch
  automatically by file extension (`.html`, `.svg`, `.png`, `.pdf`), added `Base.show` methods
  for `"image/svg+xml"`, `"image/png"`, and `"application/pdf"`, and added
  `test/plotting/test_static_export.jl` alongside updated visualization documentation and
  downstream CLI export contracts.

**Publication Plot Scheme & New `plot_result` Dispatches (`#963`–`#970`)**

- **Rendering Fixes, CVD Palette & Domain-Adaptive `:default` Theme (`#963`–`#965`)**: Resolved
  plotting rendering edge cases, consolidated shared plotting helpers, migrated the default
  series palette to a color-vision-deficiency-safe scheme (`_PLOT_SERIES` / `_PLOT_SERIES_DARK`),
  and introduced the `:default` publication theme (distinguishing `:cross_section` open L-spines
  from `:time_series` closed four-spine frames, dashed-perimeter confidence ribbons, external
  non-occluding bottom legends, and three-tier figure headers).
- **Grid Ergonomics & Calendar/Shading Primitives (`#966`–`#967`)**: Added `share_y=:row` matrix
  grids, `aspect=:equal` square unit-circle eigenvalue/root plots, integer horizon/lag ticks,
  horizontal entity bar charts, calendar date axes, date-pair `shade=` bands, and forecast-origin
  reference dividers.
- **26 New `plot_result` Dispatches & Lint Gate (`#968`–`#969`)**: Added `plot_result` methods
  for `TVPVARPosterior`, `MFVARPosterior`, `GLPHyperparameters`, `QuantileVARModel`,
  `QuantileFAVAR`, `VBQuantileFAVAR`, `MidasForecast`, `ThresholdForecast`, `STARForecast`,
  `NowcastForecast`, `SSJImpulseResponse`, `HAGridDiagnostics`, `DCEGMDistribution`,
  `DCEGMEquilibrium`, `DCEGMTransition`, `KhanThomasTransition`, `IntermediaryTransition`,
  `CTTwoAssetTransition`, `LifeCycleTransition`, `PolicyCausalEffects`, `BaselinePath`,
  `PolicyForecast`, `SelectionResult`, `WildClusterBootstrap`, `AndersonRubinCI`, and
  `LPIVARBand`, verified by `test/plotting/test_plot_new_dispatches.jl` and the automated
  `test/plotting/test_plotrule_lint.jl` gate.

**Unified Estimation Reporting & Tri-Backend Parity (`#971`–`#977`)**

- **Unified Headers & Tables Across All Model Families (`#971`–`#975`)**: Standardized
  two-column estimation summary headers and report tables across microeconometric, panel,
  GLM/MLE, IV, DiD, GMM/SMM, macro, time-series, forecast, Bayesian posterior, and hypothesis
  test result types, eliminating raw `println` display bypasses.
- **Tri-Backend Parity Gate (`#976`)**: Added automated `:text` / `:latex` / `:html`
  `report(io, x)` parity testing across result types and refreshed display goldens.

**Typed Diagnostics, Numerical Robustness & Concurrency (`#978`–`#985`)**

- **Complete `MacroModelError` Hierarchy (`#978`–`#979`)**: Exported `SpecificationError`,
  `DataValidationError`, `DSGESolveError`, and `StochasticSingularityError` alongside existing
  `MacroModelError` subtypes, replacing bare `ErrorException` and `@assert` validation sites
  across `src/` with typed diagnostics.
- **Collinearity, Singularity & Convergence Guards (`#980`–`#983`)**: Added QR collinearity
  omission, IV rank checks, panel `NaN` filtering, HDFE singleton dropping, `LinearAlgebra`
  singularity guards, `ForwardDiff.Dual`-safe jitter in `safe_cholesky`, universal
  convergence/health warnings without session-muting `maxlog=` traps, and the automated
  `test/core/test_diagnostic_lint.jl` regression gate.
- **Factor Bootstrap Concurrency Fix (`#985`)**: Eliminated a mutable `Core.Box` capture race
  in `_qfm_se_bootstrap`.

---

## v1.1.4

Constrained DSGE solver engine upgrade release (closes `#944`), migrating the built-in GPL-3.0-only
interior-point NLP backend from the pinned `MadNLP` `0.8.x` package to the modular `MadNLPCore` +
`MadCore` (`0.12+`, MIT) engine paired with Julia's stdlib `SuiteSparse` (`UmfpackSolver`, GPL-2.0+).

**Dependencies & Solver Engine**

- **Modular `MadNLPCore` `0.12+` + `SuiteSparse` Migration (`#944`)**: Replaced `MadNLP = "0.8"` in
  `[deps]`/`[compat]` with `MadNLPCore = "0.12"` and `SuiteSparse = "1"`, activating
  `MadCoreSuiteSparseExt` (`MadNLPCore.UmfpackSolver`) automatically while keeping `MUMPS_seq_jll`
  (CeCILL-C), `HSL`, and `OpenBLAS32_jll` completely out of the default dependency graph (and
  dropping `LDLFactorizations` from default installs). The public `solver=:madnlp` API is unchanged.
- **Fixed-Variable `jtprod!` & BLAS Thread Hygiene**: Implemented `NLPModels.jtprod!` on
  `_DSGESSNLPModel` and `_DSGEPFNLPModel` so fixed-variable bounds (`lower == upper`) work cleanly
  under `MadCore`'s `MakeParameter` multiplier recovery, and wrapped `MadNLPCore.madnlp` calls in
  `_with_single_blas_thread` so OpenBLAS thread counts are restored after constrained solves.
- **License Compliance CI Gate**: Tightened `.github/workflows/CI.yml` (`license-compliance`) to
  assert `MadNLPCore` and `SuiteSparse` in `[deps]` and forbid `MadNLP`, `HSL`, and
  `OpenBLAS32_jll` alongside `Ipopt`/`MUMPS_seq_jll`/`PATHSolver` in the default resolved manifest.

---

## v1.1.3

Bayesian DSGE / SMC``^2`` / particle-smoother correctness, multi-threaded scalability, and SMC
algorithm enhancement release (closes `#945`–`#951`), fixing critical nonlinear particle-filter,
smoother, and SMC/SMC``^2`` numerical bugs while delivering thread-count-invariant (`1T == NT`)
multi-threaded speedups across BVAR, SMC/SMC``^2``, Bayesian DSGE post-estimation, particle
smoothing, and DSGE-VAR workflows.

!!! note "Correctness Fixes (Numerical Output Changed)"
    This release resolves mathematical defects in nonlinear particle filtering, particle smoothing,
    and SMC/SMC``^2`` (`#946`, `#949`, `#950`):
    - Perturbation PF (`_pf_transition_pruned!`) and particle smoother (`_nonlinear_transition`)
      now evaluate control variables on lagged state components and current shocks (fixing the S-01
      control-timing bug), and Projection PF applies shock impacts to controls as well as states.
    - `dsge_particle_smoother` preserves carried non-uniform log-weights across skipped resamples
      via `_pf_increment!`, eliminating downward log-likelihood bias.
    - Projection PF resets `ws.weights`/`ws.log_weights` on workspace reuse (`#946`).
    - SMC``^2`` `_exchange_step!` applies exact Chopin et al. (2013 §3.4) exchange weights,
      `_conditional_smc!` updates the full reference trajectory ``1:T_{\text{obs}}`` on all three
      state spaces, the `-1e10` sentinel is removed (all-failed runs now error clearly; `:smc2`
      bootstrap PF requires positive `measurement_error`), and delayed acceptance no longer locks
      when an incumbent particle has `ll_cheap == -Inf`.

**New**

- **Herbst–Schorfheide Adaptive SMC Scaling & Randomized Blocking (`#951`)**: `SMCState` now tracks
  an adaptive proposal scale `c_scale` updated per tempering stage toward 25% acceptance via the
  Herbst & Schorfheide (2014, 2015) logistic rule. Added `n_blocks::Int=1` to `estimate_dsge_bayes`
  (`:smc` and `:smc2`, RA and HA) for randomized conditional-covariance parameter blocking per stage.
- **Single-Solve Delayed Acceptance & Auto-Sized `n_screen` (`#951`)**: Factored
  `_solve_and_build_state_space` and `_run_pf_on_state_space` so two-stage delayed acceptance solves
  the DSGE model at most once per proposal (and at Stage 0 / `_exchange_step!`), reusing the built
  state space across Stage 1 and Stage 2. Changed `n_screen` default from `200` to `nothing`
  (auto-sized to `clamp(n_particles ÷ 5, 20, n_particles ÷ 2)` for `n_particles > 20`; warns if an
  explicit `n_screen >= n_particles` is passed).
- **Parallel Multi-Chain RWMH (`#948`)**: Added `n_chains::Int=1` to `estimate_dsge_bayes` for
  `method=:mh` (both RA and HA), running independent chains concurrently with dispersed starting
  points and deterministic per-chain RNG streams. Stored `n_chains::Int` on `BayesianDSGE` (with
  v1 JLD2 backward compatibility defaulting to `1`) and updated `mcmc_diagnostics` and
  `posterior_summary` to compute true multi-chain split-``\hat{R}`` and bulk/tail ESS across
  ``2 \cdot n_{\text{chains}}`` half-chains.

**Performance**

- **Thread-Count-Invariant BVAR Parallelism (`#945`)**: Parallelized `process_posterior_samples` and
  `historical_decomposition(::BVARPosterior)` (`threaded::Bool=true` default on `irf`, `fevd`, and
  `historical_decomposition`) with pre-generated per-draw seeds (`1T == NT` bit-exact), lock-free
  small-matrix Haar QR in `generate_Q`, and hoisted `Phi_L` products in `identify_sign`.
- **SMC / SMC``^2`` Thread Scaling & Small-Matrix Kalman (`#947`)**: Eliminated multi-threaded
  SMC/SMC``^2`` regressions via scoped single-thread BLAS (`_with_single_blas_thread`),
  Julia-1.10-compatible dynamic work-stealing (`_parallel_for_worksteal`), lock-free pure-Julia
  small-matrix Kalman kernels (``\le 16`` states/obs/shocks), deduplicated `linearize`/`gensys`
  Jacobians, suppressed nested threading in projection/PFI SMC``^2``, and zero-warning ``H = 0``
  state-space guards.
- **DSGE-Bayes, Smoother & DSGE-VAR Parallelism (`#948`)**: Parallelized `posterior_mode` numerical
  Hessians, `bridge_sampling_ml`, `irf`/`fevd`/`simulate`/`posterior_predictive`/`prior_predictive`/
  `posterior_predictive_check`/`historical_decomposition` on `BayesianDSGE`, `dsge_particle_smoother`
  backward trajectories, and fixed-``\theta``/joint `estimate_dsge_var` (with unique-``\theta``
  deduplication) plus `irf`/`fevd`/`historical_decomposition` on `DSGEVARPosterior` (hoisting
  `construct_var_matrices` outside the draw loop) — all bit-exact across thread counts.

**Fixed**

- **Projection PF Weight Contamination (`#946`)**: Reset `ws.weights` and `ws.log_weights` uniformly
  in `_pf_initialize_projection!`, `_allocate_pf_workspace`, `_resize_pf_workspace!`, and projection
  resampling paths, eliminating cross-particle likelihood contamination and `1T`/`4T` divergence.
- **Nonlinear PF & Particle Smoother Math (`#949`)**: Fixed S-01 lagged-state control timing in
  `_pf_transition_pruned!` and `_nonlinear_transition`, full-vector shock impacts and stationary
  Lyapunov initialization in Projection PF, and carried-weight accumulation in `dsge_particle_smoother`.
- **SMC / SMC``^2`` / CSMC Defects (`#950`)**: Implemented exact Chopin et al. (2013) exchange weights
  in `_exchange_step!`, removed `-1e10` likelihood sentinels with active-support tempering bisection
  and explicit all-failed errors, fixed delayed-acceptance `-Inf` lock, and repaired full backward
  reference-trajectory updating in `_conditional_smc!`.
- **HA-DSGE SSJ Stabilization Determinacy Flag**: Updated `_ssj_realize` to mark `eu = [1, 1]` after
  stabilizing truncated Ho-Kalman ``G_1`` spectral radius to `0.999`, restoring finite HA Kalman
  likelihoods on Huggett and Krusell–Smith models.

## v1.1.2

Default confidence and credible interval harmonization and universal configurability release
(closes `#936`–`#942`), aligning default interval coverage with empirical macro and micro
econometric conventions while making every interval across estimators, `confint`, `Tables.jl`,
`report`, and `plot_result` configurable to any level in ``(0, 1)``.

!!! note "Default CI Policy Shift"
    Default confidence and credible interval coverage shifts from `0.95` to **`0.68`**
    (`DEFAULT_CI_MACRO`, quantiles `[0.16, 0.5, 0.84]`) across macroeconometric, time-series,
    structural, Bayesian, and LP-DiD (`estimate_lp_did`) models, and to **`0.90`**
    (`DEFAULT_CI_MICRO`, quantiles `[0.05, 0.5, 0.95]`) across microeconometric, cross-sectional,
    discrete-choice, count, quantile, micro-panel, RDD, SUR/3SLS, GMM/SMM, cross-sectional
    `estimate_threshold`, and non-LP DiD models. Hypothesis-test significance thresholds
    (``\alpha = 0.05``) and Growth-at-Risk / Expected Shortfall tail probabilities remain unchanged.
    To reproduce pre-`v1.1.2` 95% intervals, pass `conf_level=0.95` (or `level=0.95` /
    `ci_level=0.95` / `quantiles=[0.025, 0.5, 0.975]`, or `coef_table(model; conf_level=0.95)`).

**New**

- **Domain CI Policy Constants & Helpers (`#936`)**: Exported `DEFAULT_CI_MACRO` (`0.68`),
  `DEFAULT_CI_MICRO` (`0.90`), `DEFAULT_QUANTILES_MACRO` (`[0.16, 0.5, 0.84]`),
  `DEFAULT_QUANTILES_MICRO` (`[0.05, 0.5, 0.95]`), `default_ci_level(m)`, and
  `coef_table(m; conf_level=default_ci_level(m))` for returning a coefficient `DataFrame` at any
  confidence level in ``(0, 1)``.
- **Complete `StatsAPI.confint` Coverage (`#936`, `#939`)**: Added validated `confint(m; level=...)`
  methods across 15 previously missing model/result types (`RobustRegModel`, `HeckmanModel`,
  `TobitModel`, `TruncRegModel`, `PoissonModel`, `NegBinModel`, `MultinomialLogitModel`,
  `RDDResult`, `SURModel`, `ThreeSLSModel`, `ARDLModel`, `NARDLModel`, `PMGModel`, `MidasModel`,
  `ThresholdModel`, `STARModel`, `MSRegModel`, `PVARModel`) and added a `level` keyword to
  `DIDResult`, `EventStudyLP`, and `LPDiDResult`.
- **Universal Input Validation**: Every `conf_level`, `level`, `ci_level`, `ci`, and `quantiles`
  keyword across estimation, forecasting, IRFs, `confint`, `report`, and `plot_result` validates
  strict membership in ``(0, 1)`` (rejecting `Bool`, `NaN`, `Inf`, `<= 0`, `>= 1`, and unsorted
  quantile vectors with `ArgumentError`).

**Changed**

- **Micro & Non-LP DiD 90% Defaults (`#937`)**: Updated default coverage to `DEFAULT_CI_MICRO`
  (`0.90`) across cross-sectional regressions, discrete-choice, count, quantile (`estimate_qreg`
  `alpha=0.10`), RDD, marginal effects, odds ratios, Anderson–Rubin sets, wild cluster bootstrap,
  rational inattention discrete choice, cross-sectional `estimate_threshold`, micro-panel models,
  SUR/3SLS, GMM/SMM, interactive quantile panel models, and non-LP DiD (`estimate_did`,
  `estimate_event_study_lp`, `honest_did`).
- **Macro, Time-Series, Structural, Bayesian & LP-DiD 68% Defaults (`#938`, `#939`)**: Updated
  default coverage to `DEFAULT_CI_MACRO` (`0.68`) / `DEFAULT_QUANTILES_MACRO` (`[0.16, 0.5, 0.84]`)
  across `estimate_lp_did`, all frequentist and Bayesian IRF/FEVD/dynamic-multiplier routines, all
  forecasting routines (VAR, BVAR, DSGE-VAR, VECM, ARIMA/SARIMA, ARCH/GARCH/FIGARCH, SV, MIDAS,
  static/dynamic/GDFM/quantile factor models, SETAR, STAR, Markov-switching), spectral/ACF/PACF/CCF
  bands, Bayesian posterior summaries (`BVARPosterior`, `BayesianFAVAR`, `TVPVARPosterior`,
  `BayesianDSGE`, `DSGEVARPosterior`, `SVModel`, `RIEstimationResult`, `CGTestResult`), and
  `bai_perron_test` break-date intervals.
- **Dynamic Display & D3 Plotting (`#940`)**: Replaced all hardcoded `1.96`, `0.025`/`0.975`, and
  static `"95% CI"` labels in `report`/`show` tables and D3 visualizations with dynamic
  `"$(pct)% CI Low"` / `"$(pct)% CI High"` headers, dynamic LP footnotes, and `conf_level`
  configurability on every `plot_result` dispatch (including `RDDResult` honoring `r.level`).
- **`BaiPerronResult` & `CorTestResult` (`#939`, `#940`)**: Added a trailing `conf_level` field
  (with backward-compatible constructors and v1 JLD2 deserialization defaults) and configurable
  `conf_level` keyword to `bai_perron_test` (default `0.68`) and `cor_test` (default `1 - alpha`).

**Fixed**

- **Closed-Form Hansen (2000) Threshold Critical Values (`#939`)**: Replaced the 3-point lookup
  table (`0.90`, `0.95`, `0.99`) in `_hansen2000_crit` with the exact Hansen (2000, Theorem 1)
  formula ``c(\alpha) = -2 \ln(1 - \sqrt{1 - \alpha})``, supporting any `ci_level` in ``(0, 1)``.
- **Degenerate ACF Confidence Bands (`#939`)**: `_zero_acf_result` now computes
  ``z_{\alpha/2}/\sqrt{n}`` at the caller's `conf_level` instead of hardcoded `1.96 / sqrt(n)`.
- **`QuantileRegModel` `alpha` Persistence (`#936`)**: Stored `alpha` on `QuantileRegModel`
  (preserving `manifest` as the trailing field for `_with_manifest` and v1 JLD2 compatibility)
  so `DataFrame(m)`, `confint(m)`, and `report(m)` reflect the estimated confidence level.
- **`DSGEVARPosterior` `Tables.jl` Bounds (`#936`)**: Fixed `Tables.jl` / `DataFrame` output on
  `DSGEVARPosterior` to compute posterior `ci_lower`/`median`/`ci_upper` at `DEFAULT_CI_MACRO`
  (68%) rather than hardcoded 5%/95% quantiles.

## v1.1.1

License compliance and solver dependency release (closes `#930`–`#933`), updating the package
license from the `-or-later` GPL-3.0 variant to `GPL-3.0-only` and removing GPL-incompatible binaries and
commercial dataset series from default redistribution with zero performance regression.

**Changed**

- **License (`GPL-3.0-only`)**: Updated package license notices and source headers from
  the `-or-later` GPL-3.0 variant to GNU General Public License v3.0 (`GPL-3.0-only`).
- **Constrained DSGE NLP Solver (`#930`)**: Demoted `Ipopt` (`Ipopt_jll` EPL-2.0 without active
  Exhibit A Secondary Licenses; `MUMPS_seq_jll` CeCILL-C) from `[deps]` to `[weakdeps]`
  (`ext/MacroEconometricModelsIpoptExt.jl`), removing 10 transitive C/Fortran JLLs from default
  installs. Added a built-in GPL-3.0-compatible sparse interior-point solver (`solver=:madnlp`,
  default when `NonlinearConstraint` is present) powered by `MadNLP` (`0.8.x`, MIT), `NLPModels`
  (MPL-2.0), `SuiteSparse` UMFPACK (GPL-2.0+), and exact `ForwardDiff` block-tridiagonal
  Jacobians and block-pentadiagonal Lagrangian Hessians. `solver=:ipopt` (`import Ipopt`) and
  `solver=:path` (`import PATHSolver`) remain available as opt-in weak-dependency extensions.
- **Non-MKL `NonlinearSolve` Dispatch & CI License Gate (`#931`)**: `compute_steady_state`
  explicitly passes `NonlinearSolve.LinearSolve.LUFactorization()` (OpenBLAS BSD-3) to
  `NonlinearSolve.TrustRegion` so default steady-state solves never dispatch to proprietary Intel
  `MKLLUFactorization`. Added a `license-compliance` CI workflow job and `THIRD_PARTY_LICENSES.md`
  documenting vendored assets (`d3.v7.min.js` ISC, US Census X-13 port) and downstream
  `LocalPreferences.toml` requirements (`[LinearSolve] LoadMKL_JLL = false`, `[FFTW] provider = "fftw"`).
- **Bundled Datasets & Attribution (`#932`)**: Filtered `data/fred_md.toml` (126 → 114 series)
  and `data/fred_qd.toml` (245 → 226 series) to US federal government public-domain series only
  (removing commercial S&P, Moody's, University of Michigan, CBOE, Freddie Mac, Conference Board,
  Baker–Bloom–Davis, Nikkei, NASDAQ, and spliced WTI series) and fixed invalid non-UTF-8 bytes in
  both files. Added mandatory CC-BY-4.0 license, URL, attribution, and modification metadata to
  `data/pwt.toml`, and created `DATA_LICENSES.md` covering all 13 bundled datasets plus a snippet
  for loading the full official St. Louis Fed FRED-MD/FRED-QD CSVs directly.
- **Compat**: Updated `SHA` compat to `"0.7, 1"` for warning-free Julia 1.13 support.

## v1.1.0

Major econometric expansion introducing five new method families across 46 issues
(closes `#883`–`#928`): Quantile Factor Models and Quantile FAVAR (`#883`–`#892`,
`#924`), One-Sided, Cointegrated ``I(1)``, and Time-Varying Generalized Dynamic
Factor Models (`#893`–`#900`, `#925`), Non-Gaussian SVAR Inference and Structural
SVARMA (`#901`–`#908`, `#926`), ABCD Invertibility and DSGE-VAR (`#909`–`#915`,
`#927`), and Rational Inattention (`#916`–`#923`, `#928`). Adds full ecosystem
integration across all 48 new result types (1-arg `plot_result`, `Tables.jl` /
`long_table`, versioned `save_model` / `load_model`, `report`, `refs`, and synthetic
DGPs). No breaking changes; existing APIs and struct constructors remain backward
compatible. Numerical output changes for FHLR GDFM forecast standard errors and
one-sided causal filtering (`#893`), and for non-Gaussian ML / PML SVAR asymptotic
standard errors (`#901`).

**New**

- **Quantile Factor Models & Quantile FAVAR (`#883`–`#892`, `#924`)**: Portnoy–Koenker
  Frisch–Newton interior-point quantile solver and batched panel kernel (`#883`),
  Chen–Dolado–Gonzalo (2021) Iterative Quantile Regression (`estimate_qfm`) with
  convolution-smoothed asymptotic/bootstrap standard errors (`#884`, `#885`), rank and
  factor-number selection (`ic_criteria_qfm`, `#886`), multi-quantile factor grids with
  spanning and loading-constancy diagnostics (`QuantileFactorGrid`, `test_qfm_spanning`,
  `test_qfm_loading_constancy`, `#887`), interactive quantile panel fixed-effects models
  (`estimate_xtqreg_factors`, `#888`), distributional QFM forecasting and Growth-at-Risk
  (`forecast`, `growth_at_risk`, `#889`), Quantile VAR and Ando–Tsay (2011) Quantile
  FAVAR with `vcov`/`confint`, quantile IRFs, and panel QIRFs/forecasts (`estimate_qvar`,
  `estimate_qfavar`, `qirf`, `qfavar_panel_irf`, `qfavar_panel_forecast`, `#890`), plus
  synthetic DGPs (`dgp_quantile_factors`, `dgp_qfavar`, `#891`–`#892`).
- **One-Sided, Cointegrated ``I(1)``, and Time-Varying GDFM (`#893`–`#900`, `#925`)**:
  Forni–Hallin–Lippi–Zaffaroni (2015, 2017) one-sided infinite-rank GDFM and singular
  dynamic factor VAR inversion (`estimate_gdfm_fhlz`, `FHLZModel`, `#894`), dynamic factor
  rank tests and selection (`hallin_liska`, `bai_ng_q`, `amengual_watson_q`,
  `onatski_q_test`, `onatski_q_select`, `ahn_horenstein`, `onatski_ed`, `#895`),
  Barigozzi–Lippi–Luciani (2020, 2021) non-stationary cointegrated ``I(1)`` GDFM
  (`estimate_gdfm_i1`, `CointegratedGDFM`, `#896`), spectral FEVD, band-pass filtering,
  and real-time Eurocoin indicator (`spectral_fevd`, `bandpass_gdfm`,
  `eurocoin_indicator`, `#897`), Eichler–Motta–von Sachs (2011) locally stationary
  time-varying spectral GDFM (`estimate_tv_gdfm`, `TimeVaryingGDFM`, `#898`), ragged-edge
  EM-spectral GDFM nowcasting (`nowcast_gdfm`, `GDFMNowcastResult`, `#899`), and
  infinite-order dynamic factor DGP (`dgp_infinite_gdfm`, `#900`).
- **Non-Gaussian SVAR Inference & Structural SVARMA (`#901`–`#908`, `#926`)**: Multi-start
  L-BFGS and asymmetric mixture extensions (`#901`), Lanne–Meitz–Saikkonen (2017) complete
  identification, 16-block Hessian, and 1/3-step ML estimation (`estimate_lms_svar`,
  `lms_project_B`, `LMSSVARResult`, `#902`), structural hypothesis battery and non-Gaussian
  diagnostics (`test_svar_hypothesis`, `diagnose_nongaussian_svar`, `recursiveness_hypothesis`,
  `impact_zero_hypothesis`, `impact_linear_hypothesis`, `long_run_hypothesis`,
  `horizon_irf_hypothesis`, `mixed_svar_hypothesis`, `nonlinear_svar_hypothesis`, `#903`),
  Lanne–Luoto (2021) co-kurtosis GMM and MSC/RMSC moment selection (`estimate_lanne_luoto_gmm`,
  `select_gmm_moments`, `LanneLuotoGMMResult`, `#904`), Gouriéroux–Monfort–Renne (2020)
  non-fundamental Strong SVARMA (`src/svarma/`: `SVARMAModel`, `estimate_ssvarma`,
  `ssvarma_filter_shocks`, `fundamentalness_regime`, `blaschke_representations`,
  `dgp_ssvarma`, `#905`–`#906`), and Chen–Choi–Escanciano / Forni–Gambetti fundamentalness
  tests plus CvM ICA (`test_fundamentalness`, `test_sufficient_information`,
  `identify_cvm`, `#907`).
- **ABCD Invertibility & DSGE-VAR (`#909`–`#915`, `#927`)**: Canonical state-space
  `ABCDSystem` and minimal state extraction (`abcd_representation`, `to_abcd`, `#909`),
  Fernández-Villaverde–Rubio-Ramírez–Sargent–Watson (2007) Poor Man's Invertibility
  Condition and Komunjer–Ng zeros (`poor_mans_invertibility`, `is_invertible`, `#910`),
  Hansen–Sargent DARE Wold innovations representation and forecast-sufficiency diagnostics
  (`innovations_representation`, `forecast_sufficiency`, `#911`), shock recoverability
  ``R^2_j``, population VAR(``p``), and 3-way DSGE-vs-SVAR IRF auditing
  (`shock_recoverability`, `population_var`, `compare_dsge_svar_irf`, `#912`),
  observable-set invertibility search (`search_invertible_observables`, `#913`), and
  Del Negro–Schorfheide (2004, 2007) Bayesian DSGE-VAR(``\lambda``) prior, marginal
  likelihood profiling, and posterior estimation (`dsge_var_prior`, `dsge_var_logml`,
  `select_dsge_var_lambda`, `estimate_dsge_var`, `#914`).
- **Rational Inattention (`#916`–`#923`, `#928`)**: Generalized Schur DARE solver and
  correlated observation-state noise `G` in `SteadyStateKalman` (`steady_state_kalman`,
  `#916`), dedicated `src/ri/` module implementing Sims (2003, 2010) steady-state LQG
  Kalman filter (`solve_ri_kalman`, `RationalInattentionProblem`, `#917`), Afrouzi–Yang
  (2021) dynamic LQG RI transition path solver (`solve_ri_transition`, `#918`), joint
  state-space mapping, inertial IRFs, and RI noise FEVD (`to_statespace`, `#919`), Kalman
  MLE/Bayesian estimation of information cost and Coibion–Gorodnichenko rigidity diagnostics
  (`estimate_ri`, `coibion_gorodnichenko_test`, `implied_cg_slope`, `#920`), Maćkowiak–Wiederholt
  multi-block attention allocation and sequence-space RI Jacobian (`solve_mw_attention`,
  `rational_inattention_jacobian`, `#921`), Matějka–McKay (2015) and Caplin–Dean–Leahy
  (2019) discrete-choice RI (`solve_ri_discrete`, `ri_iia_diagnostic`, `estimate_ri_logit`,
  `#922`), and dedicated Rational Inattention documentation ([Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), `#923`).
- **Ecosystem Integration (`#891`, `#892`, `#900`, `#908`, `#915`, `#923`)**: 45 new
  1-arg `plot_result` interactive D3.js dispatches across all five series (277 total),
  complete `Tables.jl` / `long_table` support across all 48 new result structs, versioned
  JLD2 serialization, `report()` summaries, and verified DOI entries in `refs()`.

**Fixes**

- `forecast(::GeneralizedDynamicFactorModel)` propagates common-component projection error
  variance alongside idiosyncratic variance across horizons ``h \ge 1``, and `estimate_gdfm`
  replaces circular FFT wrap-around with non-circular finite-lag causal/two-sided filtering
  (`#893`).
- `NonGaussianMLResult` computes the full joint Givens-angle delta-method covariance matrix
  across all likelihood parameters, and `:pml` SVAR identification computes the
  Gouriéroux–Monfort–Renne (2017) sandwich covariance (`#901`).

## v1.0.3

Robustness, interface alignment, and numerical precision release: DSGE analytical GMM
observable subsetting and arbitrary vector lags, cointegration and VECM deterministic
harmonization (Johansen Cases 1–5) and restriction tests in ``(n+1)``-space, HA-DSGE
Reiter aggregate observation mapping, full 2D metadata-preserving `TimeSeriesData`
indexing across four return shapes, SVAR and identification API unification, shock naming
standardization across all structural models, and plotting grid layout defaults and CSS
scoping (closes `#874`–`#881`). No breaking changes; struct constructors maintain backward
compatibility. Numerical output changes for Reiter HA-DSGE impact multipliers (correcting
initial impact ``h=1`` to non-zero aggregate responses) and VECM Case 2
restricted-constant critical values and likelihood ratio tests.

**New**

- `analytical_moments` for DSGE models accepts `observable_indices` to subset moments to
  observed series and arbitrary vector `lags` (e.g. `[1, 3]`), with lazy `sol.Sigma`
  unconditional covariance property access via discrete Lyapunov recursion (`#874`).
- Cointegration and VECM deterministic specification harmonized across Johansen Cases 1–5
  (`:none`, `:constant`, `:unrestricted_constant`, `:trend`, `:unrestricted_trend`) with
  Osterwald-Lenum (1992) critical values, cointegration restriction tests
  (`test_beta_restriction`) in ``(n+1)``-space for restricted constants, and lazy
  `m.eigenvalues` dynamic property exposure on `VECMModel` (`#875`).
- Reiter HA-DSGE linearization computes aggregate observation maps (`C_obs`, `D_obs`),
  and `sol.variables` exposes aggregate variable names (`["K"]`, `["r"]`) for automatic
  downstream IRF and FEVD labeling (`#876`).
- Full 2D indexing on `TimeSeriesData` (`ts[rows, cols]`) across all 4 return shapes with
  Symbol, String, Date, range, and boolean selectors, array interfaces (`axes`, `size`,
  `firstindex`, `lastindex`), and complete metadata preservation with mutation
  isolation (`#877`).
- SVAR ergonomics and API consistency: `cholesky_pattern(n)`, `add_zero!`,
  bidirectional dispatch for `estimate_svar(model, pat)` and `check_identification`,
  `instruments` keyword alias in `identify_proxy`, and `VARModel.residuals` property
  accessor delegating to `m.U` (`#878`).
- Standardized `shock_names` across all SVAR and SVEC result types (`AriasSVARResult`,
  `UhligSVARResult`, `RobustBayesResult`, `SVARModel`, `SVECResult`, `SVSVARResult`,
  `ProxySVARResult`, `HistoricalDecomposition`), with direct `irf()`, `fevd()`, and
  `historical_decomposition()` methods and HTML-escaped plot title propagation (`#879`).
- Plotting grid layout enhancements: single-shock IRF and OccBin plots default to
  `ncols = min(n, 3)`, historical decomposition defaults to 2-column side-by-side panels,
  and matrix IRFs render in strict row-major panel order (`#880`).
- Plotting scoping and batch persistence: CSS custom property `--mem-panel-width` for
  fragment isolation, D3 asset deduplication guard, and `save_plot` / `display_plot`
  vector and tuple overloads for multi-plot standalone HTML persistence (`#881`).

**Fixes**

- `irf(::HADSGESolution)` under `:reiter` evaluates contemporaneous impact through `D_obs`,
  eliminating the zero-impact anomaly at ``h=1`` and ensuring dynamic continuity with
  state transitions (`#876`).
- `test_beta_restriction` on Case 2 (`:constant`) VECMs correctly augments
  ``n \times s`` design matrices to ``(n+1)``-space, ensuring non-binding identity
  restrictions yield LR statistic ``\approx 0.0``, degrees of freedom ``0``,
  and ``p = 1.0`` (`#875`).
- `ProxySVARResult` property lookup supports both singular `instrument_names` and plural
  `instruments_names` (`#878`).

## v1.0.2

Machine-readability release: `Tables.jl` / `long_table` coverage for the TIDY
series (closes `#852`–`#867`), plus BVAR news decomposition, a sysimage-safe
dataset path, and Uhlig penalty-scale normalization (closes `#868`–`#870`).
No exported names added or removed; no struct fields changed. Two correctness
fixes change numerical output: `long_table(::MidasForecast)` horizon labels,
and the `identify_uhlig` default penalty scale (`:diff`, Uhlig 2005);
one display fix removes column-type rows from `report()` tables fed by
`Tables.jl` inputs.

**New**

- Close to 100 newly-tabular result types: count / quantile / RDD /
  SUR / 3SLS coefficients, DiD event-study results, per-category marginal
  effects, forecast evaluation and combination, policy-counterfactual
  paths and moments, input-output sector tables, the 60-type test battery
  (one row per hypothesis with 5% decisions), and DSGE/HA solutions and
  simulations.
- `long_table` for historical decompositions (+Bayesian), `BayesianFEVD`,
  `LPFEVD` (bias-corrected headline), and the ordered-model
  `marginal_effects` table.
- `nowcast_news` for `NowcastBVAR`: the Bańbura–Modugno decomposition on
  the companion state-space form, with the same revision-vs-news semantics
  and group aggregation as the DFM method.
- `identify_uhlig(...; scale)`: penalty normalization `:diff` (default,
  Uhlig 2005 first-difference std), `:residual` (legacy), `:none`, or a
  custom vector.
- Full documentation overhaul: restructured sidebar hierarchy (``\le 6`` child
  pages per group), dedicated API reference catalogs for Input-Output and
  Forecast Evaluation (`docs/src/api/io.md`, `docs/src/api/forecast_evaluation.md`),
  100% exported-symbol docstring coverage (including `Frequency` enums),
  complete `where:` symbol definitions across all display math blocks, unified
  per-page `@example` sandboxes, and a 4-tier automated documentation test suite
  (`docs/test/test_docrule_suite.jl`).

**Fixes**

- `long_table(::MidasForecast)` labels the true direct horizon `h` and
  carries the prediction standard error; the generic method sized the
  horizon from the length-1 array and mislabeled every row `horizon=1`.
- `report()` tables never print column-type names or omit rows/columns:
  the central table wrapper pins single-row name labels and no-crop
  output on all three display backends.
- `load_example` resolves the bundled-data directory at runtime instead of
  a precompile-baked depot path, so installed sysimages find the TOMLs.
- `identify_uhlig` normalizes the penalty by first-difference std by
  default (Uhlig 2005, p. 10) instead of residual std; pass
  `scale=:residual` for the previous behavior.

## v1.0.1

Plot-option and coverage release (closes `#836`–`#843`, `#845`–`#849`). No
exported names added or removed; no struct fields changed. One user-visible
default flip: spectral-density plots now default to a linear scale
(`plot_result(r; log_scale=true)` restores log10).

**New**

- Seven plot families accept new keywords (all backward-compatible defaults):
  spectral `log_scale`, density `bw`/`n_grid`, ARIMA `:resid` `lags`,
  Logit/Probit `:classification` `threshold`, penalized `log_scale`, every
  dot-and-whisker plot `conf_level`, break-test plots `level`.
- 52 new `plot_result` dispatches: unit-root, panel unit-root, panel and
  residual cointegration, portmanteau, causality, specification, count /
  quantile / robust / panel models, and DiD diagnostics — plus a stacked-bar
  view for Bayesian historical decompositions.
- `forecast(::NowcastBridge)`, mirroring the DFM/BVAR forecast interface.

**Fixes**

- `ct_kfe` raises a typed `SingularSystemError` (with a finer-grid hint)
  instead of leaking a raw `SingularException` on degenerate coarse grids.
- Built-in dataset count corrected to thirteen (`:mp_shocks`); StatsAPI
  statistic-field exceptions (`ERSResult.P_T`, Ng-Perron multi-statistics)
  documented; MRIO download verification documented as opt-in until checksums
  are registered.

## v1.0.0

First major release. **Breaking**: downstream `[compat]` of `MacroEconometricModels = "0.9"` no longer resolves — move the bound to `MacroEconometricModels = "1"`.

**Breaking (source level)**

- DSGE `forward_indices` / `n_expect` now catalog distinct lead *variables* (indices into `endog`), not lead-containing *equations*; `LinearDSGE.Pi` carries one expectational-error column per lead variable (`#223`). Models whose equations share a lead get a smaller, correct `n_expect` (the NK block: 3 → 2). Code reading `forward_indices` as equation indices or pinning `Pi` width must be updated.
- Two-asset HA `compute_steady_state` closer rewritten as nested bisection: kwargs `rb_init`, `relax_K`, `relax_rb` removed (unknown kwargs error); new `k_lo`, `k_hi`, `inner_max_iter`, `k_atol`, `stable_iters`; retuned defaults (`tol = 2e-3`, `hh_max_iter = 500`, `howard_steps = 0`) (`#709`). Steady-state values can differ slightly from the damped-updater path.

**New**

- Julia 1.13 support: SVAR internals accept any `LowerTriangular` backing store (`cholesky().L` changed wrapper in 1.13).
- Test hardening (`#258`): `isfinite`-only assertions guarding statistical quantities tightened to value assertions (bounds, identities, determinism checks) across the suite.
- No exports added or removed.

---

## v0.9.7

Patch on the `0.9` series: identification and solver follow-ups from the v0.9.5–v0.9.6 backlog (`#814`–`#816`, `#829`, `#830`). Downstream `[compat]` of `MacroEconometricModels = "0.9"` still resolves. **Changed numerical output**: `identify_uhlig` sign-normalizes uniquely determined columns, so previously sign-flipped penalty rotations now satisfy the imposed signs.

**Correctness**

- `identify_uhlig` sign-normalizes columns that carry a sign restriction after the search (zeros are preserved under a column sign flip). Uniquely determined rotations (`free_dim = 1`) no longer land on the sign-flipped Cholesky with a dummy penalty of 0.0 from a 0-parameter Nelder–Mead run (`#814`).
- `compute_steady_state` on an infeasible model throws `DSGESolveError` from the residual gate rather than a LinearSolve world-age `MethodError` on the QR-fallback path (`#816`).

**New**

- IV-GMM first-stage F: pass `X` and `Z` to `estimate_gmm` to store `first_stage_F` (Stock–Yogo partial F) on `GMMModel`; `report` / `gmm_summary` print it and warn when F < 10 (`#815`).
- `physical_nodes(sol)` rescales `ProjectionSolution.collocation_nodes` from Chebyshev `[-1, 1]` to physical state levels. The field comment documents the convention (`#829`).
- `estimate_structural_dfm` accepts `:lewis_tvv`, `:sv_em`, and `:gmm_moments` (plus `id_kwargs` forwarded to `compute_Q`) (`#830`).

---

## v0.9.6

Minor release on the `0.9` series: statistical identification from volatility dynamics —
Lewis (2021) model-free TVV-GMM and Bertsche–Braun (2022) SV-SVAR EM
(`#823`–`#827`, parent `#739` item 7). Downstream `[compat]` of
`MacroEconometricModels = "0.9"` still resolves. **Changed numerical output**: none on
existing paths — the new estimators only take effect when requested.

**New**

- `identify_lewis_tvv`: GMM on lagged cross-moments of squared shocks (Lewis 2021),
  no variance law assumed; one-step / two-step / CUE weighting, multi-start
  globalization, portmanteau weak-identification screen (`weak_id`), and J-test.
  Recovery: `q_distance` below `0.25` (mean over 3 draws) on the SV fixture at
  `T = 20000` (`#824`).
- `identify_sv_svar`: EM maximum likelihood under AR(1) log-volatility (Bertsche–Braun
  2022, EM-2 with mixture Kalman smoother); rotation-only M-step with scales frozen
  at the OLS Cholesky factor, full/partial identification via `hetero`, smoothed
  log-volatilities in `H_smooth`. Recovery: Procrustes distance below `0.2` at
  `T = 2000` (`#825`).
- `compute_Q` symbols `:lewis_tvv` and `:sv_em` with registry entries (25→27 methods),
  so `irf`, `fevd`, and `historical_decomposition` accept both estimators through the
  standard `method=` keyword (`#826`).
- Recovery table, T×n benchmark timings (lewis <0.1s/0.8s/14s; sv-em 6s/6s/87s
  on the (n,T) grid), `id_tvv.md` / `id_sv_svar.md` documentation pages,
  `save_model` / `load_model` round-trips for both result types, and loud negative
  controls (homoskedastic data trips `weak_id`; proportional variance shifts reject
  the J-test) (`#827`).

---

## v0.9.5

Minor release on the `0.9` series: Smolyak sparse-grid and multi-control value-function iteration
(DSGE `#817`–`#821`, parent `#620` §2). Downstream `[compat]` of `MacroEconometricModels = "0.9"`
still resolves. **Changed numerical output**: none on default paths — the tensor VFI path is
bit-identical to v0.9.4 and `optimizer=:auto` keeps the legacy 1-D scan for one control. The new
`grid=:smolyak` / `:fminbox_nm` / `:fminbox_lbfgs` paths only take effect when requested.

**New**

- `grid=:smolyak` for `vfi_solver`: Smolyak sparse-grid Bellman iteration with a
  Chebyshev-collocation interpolant refit every sweep (reused LU factorization); `grid=:auto`
  routes `nx ≤ 3` to tensor and `nx ≥ 4` to Smolyak (41 nodes at `nx=4, μ=2` vs 20,736 uniform).
  Anisotropic `smolyak_mu` vectors spend resolution on slow-moving states (31 nodes beat 41
  isotropic nodes 15x on Euler error in the 4-state test model). `ProjectionSolution.smolyak_levels`
  is filled and `evaluate_value` works on Smolyak solutions (`#817`, `#819`, `#821`).
- Multi-control Bellman maximization: `optimizer=:auto` keeps `:grid1d` for one control and
  selects derivative-free `Optim.Fminbox(NelderMead())` for control vectors, with
  `:fminbox_lbfgs` (central finite differences) for smooth problems, `optimizer_opts` forwarded
  to `Optim.Options`, and deterministic best-of-seeds globalization over warm start, midpoint,
  and corners (`#818`).
- Solver docs: Smolyak routing/node-count tables, optimizer routing table, per-dimension-μ
  tuning guide, VFI-Smolyak vs PFI-Smolyak guidance, and worked 4-state Smolyak plus 2-control
  labor examples (`#820`). Surplus-driven adaptive refinement stays future work (`#821`).

---

## v0.9.4

Patch on the `0.9` series: public DGP simulation API (`src/dgp/`, 40 exports) and rng-first test seeding across the suite (DGP series, `#790`–`#807`, `#813`). Downstream `[compat]` of `MacroEconometricModels = "0.9"` still resolves. **Changed numerical output** for `compare_var_lp` and SMM `j_test` under identity weighting (both bugfixes, below).

**New**

- Public simulation library: truth-returning `dgp_*` simulators for VAR/SVAR, VECM and panel cointegration, ARIMA, GARCH/SV/MGARCH/MIDAS, dynamic factors, LP-IV/state-dependent/propensity, cross-section/panel/DiD, regime-switching, and GMM, plus analytic helpers (`var_irf`, `var_fevd`, `lyapunov_gamma0`, `arma_spectrum`, `mm_aggregate`; `#790`, `#813`).
- Simulation guide and DGP API reference (`#813`).
- Suite-wide explicit `Xoshiro` seeding (no global RNG) with a white-noise lint (`#790`–`#807`).

**Correctness**

- `compare_var_lp` aligns VAR Θ to LP Θ row-wise (off-by-one horizon fix; DGP-05 `#794`).
- SMM `j_test` reports a `NaN` p-value under identity weighting (the χ² limit needs efficient weighting; M-29 policy; DGP-08 `#797`).

**Also**

- `_smooth_lp_cv_errors` rejects unknown keyword arguments instead of silently ignoring them (`#794`).
- Johansen display normalizes numerical-noise `-0.0` via `_fmt` (display only; `#790`).
- Randomized-estimator default RNGs move `MersenneTwister` → `Xoshiro`: same-seed streams differ from `≤ v0.9.3`, but `seed=` / `reproduce` still bit-reproduce from the recorded seed.

---

## v0.9.3

Patch on the `0.9` series: `save_model` / `load_model` for every result type (DSER `#759`--`#773`, RSER `#774`--`#788`). JLD2 is a hard dependency. `SERIALIZATION_FORMAT_VERSION` stays `1`. Downstream `[compat]` of `MacroEconometricModels = "0.9"` still resolves.

**New**

- `save_model` / `load_model` cover `ModelSpec`, representative-agent solutions, Bayesian DSGE results, HA steady states and SSJ objects, DCEGM / firm / intermediary, OLG, and continuous-time families (`#759`--`#768`).
- `CRRAUtility` / `CRRAMarginalUtility` / `CRRAInverseMarginalUtility` callable structs replace anonymous household utilities (`#764`).
- `seed=` / `manifest` / `reproduce` for `BayesianDSGE` and `KrusellSmithSolution` (`#769`).
- `save_model(...; compress=true)` forwards CodecZlib compression to JLD2 (`#772`).
- Every non-DSGE fitted model, IRF/FEVD/HD, forecast, nowcast, DiD, test, counterfactual, IO, and companion result round-trips through the registry (`#774`--`#787`).
- Bundles (`Dict` / `Vector` of objects per file), `note=`, and `model_info(path)` (`#785`).
- `seed=` / `manifest` / `reproduce` for randomized non-DSGE estimators (`#786`).

**Also**

- `@float_fallback` throws `MethodError` instead of overflowing when no concrete method exists (`#758`).
- Persistence documentation, the executed-code caveat, the named-function / `CRRAUtility` requirement, and the saveable-type table (`#771`, `#788`).
- `Dynare`/HA solve-equality serialization suite and committed v1 fixtures (`#770`).
- Module-split serialization tests, report/plot equivalence helpers, and the completeness flip (`#787`).

---

## v0.9.2

Patch on the `0.9` series: SVAR identification completion (SID series, `#730`--`#756`). Downstream `[compat]` of `MacroEconometricModels = "0.9"` still resolves. **Changed numerical output** for heteroskedastic ``B_0``, the Uhlig penalty, and `irf(; method=:sign/:narrative)`.

**New**

- Proxy SVAR (`identify_proxy`, `method=:proxy`; `#740`), AB-model ML (`estimate_svar`; `#742`), max-share / news shocks (`identify_max_share`; `#741`), structural VECM (`identify_svec`; `#745`).
- Moment-based GMM (`identify_gmm_moments`; `#750`); K-regime joint ML for heteroskedastic schemes (`#739`); `label_shocks` (`#749`).
- Set-identified summaries (`median_target`, `modal_model`, `joint_band`, `sup_t_band`; `#746`) and Giacomini–Kitagawa robust Bayes (`identify_robust_bayes`; `#747`).
- Principled identifiability tests (`test_lambda_distinct`, `test_gaussian_shock_count`, `test_label_stability`; `#751`).
- ADRR narrative restrictions (`identify_narrative`; `#744`); keyword `compute_Q` registry (`#748`); RWZ rank/order checker (`#752`).

**Correctness**

- Heteroskedastic kernel is the symmetric generalized eigenproblem ``L_1^{-1}\Sigma_2 L_1^{-\top} = W\Lambda W'``, ``B_0 = L_1 W`` (no polar projection) (`#730`).
- Smooth-transition identification is joint ML, not a frozen sample split (`#738`).
- Uhlig penalty weights: 1 if the sign is satisfied, 100 if violated (`#732`).
- `irf(; method=:sign/:narrative)` returns the identified-set median (`ci_type = :identified_set`); `max_draws` defaults to 1000 (`#734`).

**Also**

- Identification documentation rewrite (`#754`): method-choice table, proxy / AB / max-share pages, structural VECM section.
- Horizon ranges, long-run zeros, ``A_0`` and bound restrictions (`#743`); Arias/Uhlig evaluated at `max_h` (`#731`); bootstrap column matching (`#733`).
- Theoretical CIs rejected for residual-based and set-ID methods (`#735`); BVAR posterior skips `IdentificationError` draws (`#736`); non-orthogonal long-run ``Q`` throws (`#737`).
- Identification result serialization (`#753`); DGP-recovery tests and identification oracle (`#755`); parallel Arias draws and ForwardDiff volume (`#756`).

---

## v0.9.1

Patch release: Structural DFM and GDFM defaults follow FGLR (2009) and FHLR lag-window spectra. `estimate_structural_dfm` and `estimate_gdfm` **change numerical output** under default keywords. Legacy paths stay: `method=:gdfm_var` and `spectral=:smoothed_periodogram`.

This is a patch on the `0.9` series. Downstream `[compat]` of `MacroEconometricModels = "0.9"` resolves here; no bound change is required.

**New**

- **FGLR structural DFM** (`#711`): default `method=:fglr` extracts `r ≥ q` static PCA factors, fits a VAR(`p`), reduces residuals to rank `q` (`K`), and identifies `H` on selected observables. Panel IRFs are ``\Lambda \Psi_h K H``. `r < q` throws.
- **FHLR lag-window spectrum** (`#720`): GDFM default `spectral=:lag_window` is the full-rank estimator ``(1/2\pi)\sum_{k=-M}^{M} w(k/M)\hat\Gamma_k e^{-ik\theta}`` with ``M=\max(3,\mathrm{round}(\tfrac12\sqrt{T}))``.
- **Selecting ``q``** (`#719`): `hallin_liska`, `bai_ng_q`, and `amengual_watson_q`. `ic_criteria_gdfm` warns when the 90% rule hits `max_q`. `estimate_structural_dfm(X, :auto; q_method=...)` consumes the selectors.
- **FHLR (2005) one-sided GDFM** (`#721`): `Z`, `factors_onesided`, `common_component_onesided` on every GDFM. `forecast(gdfm, h; method=:one_sided)` is the projection ``\hat\chi_{T+h|T}=\hat\Gamma_\chi(h)Z(Z'\hat\Gamma_X(0)Z)^{-1}Z'X_T``. `method=:spectral` is that path, **not** an AR(1) alias.
- **SDFM bootstrap IRFs, shocks, forecast, lag selection** (`#714`, `#716`, `#718`): `irf(sdfm, H; ci_type=:bootstrap)` returns panel-space residual-bootstrap bands; `structural_shocks` and `forecast(sdfm, h)` complete FAVAR parity (HD is `#729`); `p=:bic` selects the factor-VAR lag and `show` prints the companion modulus.

**Correctness**

- `fevd(::StructuralDFM)` uses the stored identification (`#710`).
- `irf(sdfm, h)` computes on demand for any horizon (`#717`).

**Also**

- `TimeSeriesData` dispatch, GDFM `varnames`, `shock_names`, accessors (`#722`).
- `refs` / `report` for SDFM and GDFM (`#724`); two stale SDFM doc sentences (`#725`).
- CI: coverage uploads from macOS on every run; the version-bump-only Codecov job is gone.
- SDFM polish (`#723`, `#726`, `#727`): `plot_result` views for SDFM/GDFM, FGLR recovery tests plus a committed Cholesky fixture, and `identification=:proxy` with first-stage F.

---

## v0.9.0

Breaking feature release: **unified `ModelSpec`** (`#630`, `#631`). One public spec type replaces `DSGESpec` / `HADSGESpec`. Leads are rational expectations (`E[t](...)` is gone). Agent keys are free names; kinds are `AbstractAgentSystem` subtypes. `solve` dispatches on `has_kind`.

This is a **0.x minor bump** and is breaking under Julia SemVer: `[compat] MacroEconometricModels = "0.8"` does **not** resolve to 0.9. Dependents must move the bound to `"0.9"`.

**New**

- **`ModelSpec{T,A}`**, `NamedEquation`, `NoAgents`, `HouseholdSystem`, `to_spec`.
- **Family kinds**: `DCEGMSystem`, `LifeCycleSystem`, `ContinuousHouseholdSystem`, `FirmSystem` (Khan–Thomas 2008), `IntermediarySystem` (Jamilov–Monacelli Bewley Banks).
- **HA**: `combine_blocks` / `HetBlock` / `MitBlock`; multi-population `solve`; OccBin errors by name on shipped real-rate HANKs.
- **OLG**: `to_spec(::BlanchardOLG)` TFP IRF; `blanchard_nk_spec` Phillips–Taylor on the same `NoAgents` residuals; `lifecycle_transition`.
- **DCEGM**: `dcegm_steady_state`, `dcegm_mit` (`method=:mit`).
- **Solvers**: sparse colored perfect-foresight Jacobian and block-tridiagonal solve; VFI infers `transition` / `control_bounds`.

**Breaking**

- Delete `DSGESpec` / `HADSGESpec` (no aliases).
- Drop `E[t](...)`; write `x[t+1]`.
- `@dsge discrete:` / `clock:` / `horizon:` set `ModelIR` flags; they do not compile family kinds — use `to_spec`.

---

## v0.8.2

Patch release: restore CI on Julia 1.10. `XLSX` 0.12.2 fails to precompile against
`XML` 0.4.5 on LTS (`XLSXError: No sheetData node found in worksheet` inside the
XLSX precompile workload). Compat is tightened to `XLSX = "0.10, 0.11"` until an
XLSX release loads on Julia 1.10 with the current XML 0.4 series. The Excel
parser extension is unchanged; `using XLSX` should resolve 0.11.x.

This is a patch on the `0.8` series. Downstream `[compat]` of
`MacroEconometricModels = "0.8"` resolves here; no bound change is required.

---

## v0.8.1

Patch release: the **Input-Output overhaul** (`#611`) — a Baqaee--Farhi production-network
layer on top of the classical column Leontief toolkit, plus MRIO trade accounting,
general SDA, RAS/GRAS, and labeled ICIO/WIOD parsers. Legacy `baqaee_farhi(io)` remains
the frozen intermediate-only Hessian; the new standard-form path is
`production_network` → `bf_equilibrium` / `baqaee_farhi(net)`.

This is a patch on the `0.8` series. Downstream `[compat]` of
`MacroEconometricModels = "0.8"` resolves here; no bound change is required.

**New**

- **Baqaee--Farhi network** (`ProductionNetwork`, `production_network`): row-oriented
  nested CES (single/two-nest, multi-factor) calibrated from column `IOData` once.
- **Exact nonlinear equilibrium** (`bf_equilibrium` → `BFEquilibrium`): Newton
  unit-cost fixed point, factor-market clearing, GDP numéraire.
- **Local second-order** (`baqaee_farhi(net)`, `BFLocal`, `BFElasticities`,
  `bf_quadratic`, `bf_shock_curve`): 2019 multi-factor ``H_A`` with incidence; shock
  curve for large-``d\log A``.
- **Wedges / markups** (`bf_wedge_decomp`, cost- vs revenue-based Domar): B\&F 2020
  Theorem 1 technology / allocative-efficiency decomposition.
- **Misallocation** (`bf_misallocation`, `bf_wedge_quadratic` → `BFMisallocation`):
  Proposition 5 ``H_\mu`` and the Harberger triangle at the efficient point;
  `:observed` is the Prop 5 Var/Cov object, not the solver Hessian.
- **Classical IO**: Leontief `price_model`, Dietzenbacher--Lahr extraction variants,
  `impact` scenario API (Type I/II + mixed), `network_stats`.
- **MRIO**: `aggregate`, `region_block`, HIY vertical specialization,
  KWW 2014 `export_decomposition` (DVA/RDV/FVA/PDC), regional footprints.
- **SDA / balancing**: general n-determinant Dietzenbacher--Los SDA (incl. emission
  SDA) and `ras` / `gras` / `balance`.
- **Parsers**: `parse_icio` / `parse_wiod` labeled MRIO recipes.

**Also**

- Windows CI: threaded single-process runner, FAST HA-DSGE/DSGE, HA-DSGE OpenBLAS
  threads, skip artifact cache upload.

---

## v0.8.0

Feature release: the **policy-counterfactual module** (`src/counterfactual/`, series
`CF-01`--`CF-24` = `#381`--`#404`) — sufficient-statistics policy analysis after
McKay & Wolf (2023), Barnichon & Mesters (2023), and Caravello, McKay & Wolf (2025).
The module is a general implementation of the *methods*, validated by a ten-identity
theorem-level oracle suite in linear laboratories (Proposition-1 exact recovery on RANK
and HA menus, rule immateriality, the optimal-policy circle, OPP ``\equiv`` optimal
projection, the Sims--Zha vs. news-based Lucas contrast, an end-to-end historical
recursion oracle, Wold-rotation invariance, model-averaging degeneracy, and
second-moment consistency) — not by replicating published tables.

**New**

- **Containers and templates**: `PolicyCausalEffects` (square news menus / thin
  empirical subsets, with draws), `PolicyRule`/`PolicyLoss` with
  peg/target/Taylor/NGDP/AIT/smoothing builders; one shared weighted-projection kernel
  with exact, least-squares, and min-norm regimes and always-surfaced
  implementation-error diagnostics.
- **Inputs from everything the package estimates**: `policy_causal_effects` adapters
  for VAR/BVAR/sign-set/LP IRFs, `baseline_path`, `wold_representation`,
  `policy_forecast` gap containers (BVAR `forecast(...; store_draws=true)` retention;
  SEP-style external route), `stacked_irf_target` + `ctw_covariance`,
  `policy_news_matrix` DSGE news menus (shared news pipeline, linear state growth),
  public `sequence_jacobian` + HA `policy_causal_effects`, and
  `cognitive_discounting`/`sticky_expectations`/`behavioral` operators.
- **Engines**: `policy_counterfactual` (McKay--Wolf), `optimal_policy`/`optimal_rule`,
  `counterfactual_moments` (with business-cycle frequency bands), `opp`/`estimate_opp`
  (reversed 60/75/90% band polarity), `constrained_opp` (ZLB/pledges via SLSQP with
  KKT diagnostics), `opp_sequence`/`opp_sensitivity`/`robust_weights` (exact three-part
  time-consistency decomposition), `irf_match`/`posterior_model_probs`/`model_average`
  (CMW model bank), `counterfactual_forecast`/`counterfactual_history` (forecast-revision
  recursion), `spanning_diagnostic`/`forecast_sufficiency`.
- **Data**: `load_example(:mp_shocks)` — quarterly US monetary panel (1960Q1--2019Q4)
  with the Romer--Romer/Wieland--Yang, Gertler--Karadi, Aruoba--Drechsel, and Ben
  Zeev--Khan shock series (NaN outside published samples).
- **UX**: `report()`/`refs()` for all nine result types (honesty verdicts, band-polarity
  notes, model-probability tables), seven `plot_result` dispatches (path overlays with
  automatic implementation-error panels, OPP fan charts, moment and spanning views), and
  a four-page "Policy Counterfactuals" documentation section.

---

## v0.7.3

Patch release resolving the issues filed by the 2026-08 documentation audit (`#516`--`#595`)
plus its follow-ups (`#598`--`#602`, `#605`--`#607`): a full documentation-site rewrite, two
new capabilities, and correctness fixes across nearly every module. **Many reported numbers
change** --- lag selection, Bayesian FAVAR, panel confidence bands, LP-DiD, RE/CRE panel
logit, the PP/PANIC/Pedroni/break-test battery, and order-1 DSGE analytical moments all
produce different (now correct) output.

**New**

- **Litterman prior for nowcasting BVARs** (`#602`): `nowcast_bvar(...; prior=:litterman)`
  fixes ``\Sigma`` diagonal so the equations separate, enabling a genuine cross-lag
  tightness knob `theta_cross` that the conjugate dummy-observation prior cannot express.
  Posterior mean verified against direct GLS and the marginal likelihood against the
  ``T \times T`` Gaussian to machine precision. Log-likelihoods are not comparable across
  priors --- the conjugate prior integrates ``\Sigma`` out.
- **Per-series break diagnostics** (`#606`): `FactorBreakResult` stores
  `series_statistics` and `series_break_dates` for the pooled factor-break tests, and
  `report` lists the top-5 breaking series. The ranking identifies breakers exactly when a
  modest subset breaks; a half-panel break rotates the factor space and contaminates
  stable series' statistics (documented).

**Correctness** (selected highlights of the ~70 behaviour fixes; the issue tracker has the full list)

- **Lag selection** (`#522`): VAR/VECM information criteria use the system parameter count
  (Lütkepohl 2005) and a common estimation sample --- `select_lag_order` no longer returns
  `max_p` mechanically on short samples.
- **Bayesian FAVAR** (`#523`, `#528`): scale-aware priors, and the BBE measurement
  equation now carries the direct ``\Lambda_y`` loading block, removing the
  factor/observable collinearity that produced explosive coefficient draws.
- **Panel bands** (`#524`): FAVAR panel IRF/forecast intervals take quantiles in panel
  space instead of mapping factor-space endpoints through the loadings.
- **Kilian bootstrap** (`#564`): `bias_correct=true` corrects the point IRF, not only the
  bootstrap draws.
- **LP-DiD** (`#540`): IPW reweighting enters the time-demeaning step, so the reweighted
  estimand matches the weighted least-squares target.
- **DiD cohorts** (`#587`, `#598`): `xtset` stores cohort *values* rather than ranks, and
  non-positive cohorts are treated as adoption periods instead of being silently dropped
  --- four of five estimators returned ATT ``= 0`` on shifted event-time panels.
- **RE/CRE panel logit** (`#600`, `#542`): the adaptive Gauss--Hermite likelihood is
  finite everywhere, the inner mode search converges (safeguarded Newton), and the
  covariance uses the Louis identity --- standard errors recover their information bound.
- **Unit-root and panel tests** (`#576`, `#581`, `#582`, `#584`): the Phillips--Perron
  correction restores a missing factor of ``T``; PANIC pools via the Bai--Ng Fisher
  combination; Moon--Perron projects the standardized panel; ADF regressions solve via QR
  and the Pedroni statistics weight by ``1/\widehat{\text{LRV}}``.
- **Structural break tests** (`#577`, `#583`, `#605`): the LM unit-root, two-break ADF,
  and factor-break family (Breitung--Eickmeier, Chen--Dolado--Gonzalo, Han--Inoue) are
  calibrated against simulated conditional null distributions --- measured sizes now fall
  in ``[0.035, 0.055]`` where several tests previously had size 0.00 or 1.00.
- **Non-Gaussian identification** (`#565`--`#570`): JADE/SOBI rotation-angle fix, a
  genuine normalized Pearson Type IV density for `:pml`, corrected GARCH initialization,
  and a centered bootstrap for restriction tests.
- **DSGE** (`#556`, `#607`): box-constrained perfect foresight solves as a semismooth
  complementarity Newton (the NK ZLB model converges in 2--3 iterations), and order-1
  `analytical_moments` reports contemporaneous control moments --- corr(state, control)
  was ``\rho`` where it should be 1.
- **Nowcasting** (`#571`--`#573`, `#575`, `#588`): full-rank dummy-observation prior
  design, data revisions are no longer mislabeled as news in `nowcast_news`, the MIDAS
  weight Jacobian is clamped consistently with the weights, and `apply_tcode` no longer
  crashes on non-positive columns.

**API and behaviour notes**

- `BayesianFEVD` axes are unified to `(variable, shock, horizon)` (`#527`).
- One-argument `refs(x)` prints to stdout and returns `nothing`; capture text with
  `sprint(io -> refs(io, x))` (`#530`).
- Nowcast-BVAR `theta` is re-purposed as the lag-decay exponent (GLP ``\alpha``) ---
  cross-lag tightness is structurally impossible in the conjugate prior; use
  `prior=:litterman` for a cross-lag knob (`#571`, `#602`).
- The EORA26 downloader throws a clear not-implemented error instead of failing obscurely
  (`#518`).

**Documentation**

- **Full documentation-site rewrite** (PR `#596`): every page rebuilt to a uniform
  skeleton (Quick Start recipes, verified `@example` blocks, keyword and return-value
  tables, topic-scoped bibliographies), a restructured API reference covering every
  export, cross-reference integrity enforced as a hard build error, and all 93 plot
  assets regenerated.
- The reproducibility footer on `report()` output is opt-in (`#521`).

---

## v0.7.2

Patch release closing the last open issues in the `#407`--`#512` range: one new
estimator family, four correctness fixes, and two API gaps. **Two reported accuracy
numbers change** --- see the correctness notes below.

**New**

- **Count-data regression** (`#427`, `EV-19`): `estimate_poisson` (IRLS on the log link,
  Gourieroux--Monfort--Trognon pseudo-ML sandwich standard errors by default) and
  `estimate_nbreg` (Negative-Binomial-2, fit jointly in ``(\beta, \log\alpha)``), with
  `dispersion_test` (Cameron--Trivedi 1990), `incidence_rate_ratio`, marginal effects,
  and `offset`/`exposure` support. Validated against R's `glm(family=poisson)` and
  `MASS::glm.nb` to 8--10 significant digits. Zero-inflated and hurdle variants are out
  of scope.
- **Markov-switching fitted values and forecasts** (`#510`): `fitted`/`predict` expose
  the regime-probability-weighted conditional mean the estimator already computed
  (`y - fitted(m) == residuals(m)` exactly), with `probs=:filtered` for the real-time
  weighting. `forecast(m, h)` for MS-AR and `forecast(m, X_new)` for switching
  regressions return an exact analytic mean path with simulated mixture bands.
- **Residuals for ordered and multinomial models** (`#507`): `residuals(m; kind=)`
  returns the ``n \times K`` response / Pearson / deviance matrix, and
  `generalized_residuals` the length-``n`` Chesher--Irish score residual for ordered
  models. Note the shape differs from the binary models, which return a vector.

**Correctness**

- **The HA Euler-error statistic was near-zero by construction where the solution was
  worst** (`#508`). It evaluated only at grid nodes, where EGM solves the Euler equation
  exactly, and flat-extrapolated above ``a_{\max}`` so that truncated cells reported
  machine-precision residuals. It is now measured off-node at cell midpoints, with
  out-of-grid cells excluded and counted. **Every HA accuracy number moves by 2.5--3.8
  ``\log_{10}`` units** --- Krusell--Smith from ``-6.04`` to ``-2.25``, one-asset HANK from
  ``-6.06`` to ``-2.28``, Huggett from ``-4.47`` to ``-1.94``. This is a metric-honesty
  change, not a solver regression; `compute_steady_state(spec; euler_points=:nodes)`
  restores the old convention and `ss.euler` carries both.
- **The continuous-time two-asset stationarity check was inverted for the kinked cost**
  (`#509`). In the KMV parameterization ``\chi_1`` multiplies the withdrawal, so a
  *larger* ``\chi_1`` is more stationary; the old test certified divergent calibrations
  (96% of mass on the ceiling) as sound. `ct_two_asset_solve` now also warns when the
  calibration cannot bound illiquid wealth instead of returning a grid artifact with
  `converged = true`.
- **A lone `a1` or `P1` was silently discarded** by `StateSpaceModel` (`#512`), returning
  a different model from the one written --- and the quieter one, differing by three
  orders of magnitude in log-likelihood. It now raises, and the explicit path validates
  dimensions.
- **Panel `report()` printed the raw covariance symbol** (`#407`) --- `cluster` rather than
  `Cluster-robust`. Cosmetic only; the covariance matrix and standard errors were correct.

**Documentation**

- Six state-space entry points documented `init_mode=:diffuse` while defaulting to
  `:kappa` (`#512`); the docstrings now match the code, with a table of what each mode does.
- `docs/src/dsge_ha.md` no longer claims "values below ``-3`` are standard in the
  literature" --- that survived on the node metric and does not survive the corrected one.

---

## v0.7.1

Documentation-only patch. No public API or numerical changes.

- **API reference completed**: added `@docs`/`@autodocs` coverage for the v0.7.0
  `EViews`-parity and new-module exports --- extended GARCH (IGARCH/CGARCH/APARCH/FIGARCH/
  FIEGARCH, GARCH-MIDAS diagnostics), multivariate GARCH, single-equation & panel
  cointegrating regression, SUR/3SLS, ARDL/NARDL/PMG, penalized/robust/Tobit/Heckman
  regression, MIDAS, ARFIMA, nonlinear & state-space forecast methods, and the
  higher-moment/bubble/distribution test battery --- so every export is registered on a
  reference page (`checkdocs=:exports`).
- Fixed the v0.7.0 documentation examples that were blocking the docs build.

---

## v0.7.0

Major feature release. Breaking (0.6 to 0.7): a large new exported API surface, and `JuMP` + `Ipopt`
are now full dependencies.

- **`EViews`-parity series** (`EV-01`--`EV-40`): nine new modules --- MIDAS (`src/midas`), ARDL/NARDL + panel
  ARDL (`src/ardl`), single-equation & panel cointegrating regression (`src/cointreg`), SUR/3SLS
  (`src/system`), multivariate GARCH CCC/DCC/BEKK (`src/mgarch`), nonlinear time series
  (threshold/SETAR, STAR/LSTR, Markov-switching; `src/nonlinear`), nonparametric density/regression
  (`src/nonparametric`), Kalman-MLE state-space + TVP regression (`src/statespace`), and forecast
  evaluation & combination (`src/fceval`) --- plus GARCH extensions (IGARCH/CGARCH/APARCH/FIGARCH/
  FIEGARCH, GARCH-MIDAS), ARFIMA, penalized/robust/Tobit/Heckman regression, IV k-class, panel
  PCSE/Prais-Winsten, and a large hypothesis-test battery (HEGY, ERS, SADF/GSADF bubbles, BDS,
  variance-ratio, EDF goodness-of-fit, residual/panel cointegration, first-generation panel unit
  root, Dumitrescu-Hurlin, long-run variance).
- **DSGE Bayesian diagnostics**: posterior mode + Laplace/bridge-sampling marginal likelihood, MCMC
  convergence diagnostics (rank-normalized R-hat, bulk/tail ESS, Geweke), Iskrev identification
  tests, prior/posterior predictive checks, sampler parameter transforms, and `Dynare` prior shims.
- **Reproducibility & serialization**: `ReproManifest`/`reproduce` and versioned
  `save_model`/`load_model` (JLD2 weak-dependency backend).
- **Tables.jl integration** for result types and **structured logging** replacing bare `println`.
- **`JuMP` + `Ipopt` promoted to full dependencies** (GPL-compatible): `solver=:ipopt` works with no
  manual `]add`; `PATHSolver` remains an optional weak dependency.

---

## v0.6.7

Documentation content and architecture, plus test-suite quality. No public API changes.

- New [First Empirical Workflow](@ref first_workflow) tutorial and [Method Selection Guide](@ref
  choosing_a_model) decision-table router.
- New narrative pages: [Generalized Method of Moments](@ref gmm), [Simulated Method of Moments](@ref smm), [Notation](@ref notation),
  [Bibliography](@ref bibliography),
  [How to Cite](@ref citation), and this changelog.
- API reference split into per-domain pages with an auto-generated type hierarchy; every exported
  symbol is now documented on exactly one reference page (`:missing_docs` is a hard build error).
- Corrected stale counts, mislabeled example series, and keyword-table defaults across the corpus.
- Test-suite compute cuts: shared fixtures and shorter simulation/grid/draw settings across the
  DSGE, heterogeneous-agent, volatility, factor, panel, and nowcast suites (with assertions kept
  discriminating), and a dedicated Extensions test group for the optional JuMP/Ipopt/PATH solvers.

---

## v0.6.6

Display quality: publication-grade `report()`/`table()` output.

- Golden-file regression harness and display invariants for the bespoke VAR/VECM/DSGE reports.
- Goldens made robust to cross-version numeric drift.

---

## v0.6.5

Heterogeneous-agent DSGE rebuild plus reliability and QA hardening (issue `#380`).

---

## v0.6.4

Solver and filter correctness fixes (issue `#378`). Numerical output changed for affected estimators.

---

## v0.6.3

README and plotting-asset refresh (issue `#377`).

---

## v0.6.2

Stage-4 Bayesian DSGE estimation validity (issues `#128`--`#150`, `#376`). Correctness fixes to the
posterior samplers, not documentation only.

---

## v0.6.1

Phase-0 correctness criticals and test-runner restructure (issue `#375`). Numerical output changed for
the affected methods.

---

## v0.6.0

[Input-Output Analysis](@ref leontief_demand) module (issue `#374`): the [`IOData`](@ref) container,
Leontief/Ghosh models, multipliers/linkages/SDA/extraction, environmental extensions,
Baqaee-Farhi (2019), and the `pymrio`-style MRIO downloaders.

---

## v0.5.1

Continuous-time and life-cycle heterogeneous-agent methods: [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha) and [Perpetual-Youth OLG Models](@ref perpetual_youth_olg)
(HJB / Kolmogorov-Forward and Blanchard 1985 perpetual youth),
and the Huggett (1993) pure-exchange example.

---

## v0.5.0

Heterogeneous-agent DSGE and higher-order analysis.

- [Sequence-Space General Equilibrium](@ref sequence_space_jacobian): SSJ (Auclert et al. 2021), Reiter (2009), and
  Krusell-Smith (1998) solvers; EGM/VFI individual solvers; Young (2010) histogram.
- `Dynare` replication suite (22 models); order ``\geq 2`` unconditional FEVD.
- Pre-linearized models via `model(linear=true)`; [First-Order Linear Perturbation](@ref first_order_perturbation) rewrite
  on a companion-QZ core.
- [Seasonal Adjustment](@ref seasonal_adjustment) coverage.

---

See [How to Cite](@ref citation) for how to reference a specific version in your work.

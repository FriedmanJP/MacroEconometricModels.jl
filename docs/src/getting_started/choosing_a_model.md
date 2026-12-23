# [Method Selection Guide](@id choosing_a_model)

This decision-table guide routes an empirical or structural research question to the appropriate `v2.0.0` estimator, solver, hypothesis test, or runtime utility across all **11 pillars** of **MacroEconometricModels.jl**. Locate the row matching your data structure and objective, then follow the `@ref` link for mathematical specifications, live keyword tables, and runnable examples. New users should review [Installation](@ref installation) and [First Empirical Workflow](@ref first_workflow) first.

## Research Domain Router

| Research Objective | Primary Entry Points | Starting Manual Pages |
|---|---|---|
| Structure, validate, transform, impute, or simulate data | `TimeSeriesData`, `PanelData`, `CrossSectionData`, `load_example`, `scale_data`, `apply_tcode`, `impute_data`, `dgp_*` | [Time Series Containers](@ref time_series_data), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Stationarity Transformations](@ref stationarity_transforms), [Missing Data Imputation](@ref missing_data_imputation) |
| Decompose, model, or forecast one time series | `filter_hp`, `filter_x13`, `estimate_arima`, `estimate_statespace`, `estimate_garch`, `estimate_ms_ar` | [Hodrick-Prescott Filtering](@ref hp_filter), [ARIMA Models](@ref arima), [Standard GARCH Models](@ref arch_garch) |
| Estimate joint macro dynamics or dynamic causal paths | `estimate_var`, `estimate_bvar`, `estimate_vecm`, `estimate_lp`, `estimate_factors`, `estimate_dcc` | [Reduced-Form Vector Autoregression](@ref var), [Linear Local Projections](@ref lp_standard), [Static Factor Models](@ref static_factors) |
| Identify structural shocks and trace transmission | `identify_cholesky`, `identify_sign`, `identify_proxy`, `identify_student_t`, `estimate_svarma`, `irf`, `fevd` | [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Non-Gaussian SVAR](@ref svar_nongaussian), [Impulse Response Analysis](@ref impulse_responses) |
| Nowcast mixed-frequency releases or score forecasts | `estimate_nowcast_dfm`, `estimate_nowcast_bvar`, `estimate_midas`, `nowcast_news`, `forecast_evaluate` | [Dynamic Factor Nowcasting](@ref nowcast_dfm), [MIDAS Regression](@ref midas), [Point Forecast Accuracy](@ref forecast_accuracy) |
| Estimate cross-sectional, discrete, panel, or causal models | `estimate_reg`, `estimate_iv`, `estimate_logit`, `estimate_panel_reg`, `estimate_did`, `estimate_gmm` | [Least Squares Regression](@ref ols_wls), [Static Linear Panel Models](@ref static_panel), [Staggered Difference-in-Differences](@ref difference_in_differences) |
| Test unit roots, cointegration, breaks, or specification | `unit_root_summary`, `test_adf`, `test_johansen`, `test_bai_perron`, `test_pesaran_cips`, `normality_summary` | [Classical Unit Root Tests](@ref classical_unit_root), [System Cointegration Tests](@ref johansen_cointegration), [Serial Correlation Diagnostics](@ref serial_correlation_tests) |
| Specify, solve, or estimate structural equilibrium models | `@model`, `@block`, `@agent`, `Economy`, `steady_state`, `solve`, `EstimationProblem`, `counterfactual_rule` | [Macro Modeling Language](@ref dsl_overview), [First-Order Linear Perturbation](@ref first_order_perturbation), [State-Space Likelihood Estimation](@ref state_space_likelihood) |
| Analyze input-output tables or production networks | `IOData`, `leontief`, `io_multipliers`, `export_decomposition`, `baqaee_farhi`, `download_io` | [Leontief Demand-Driven Analysis](@ref leontief_demand), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation) |
| Format tables, plot results, or verify reproducibility | `report`, `coeftable`, `long_table`, `plot_result`, `save_model`, `reproduce`, `with_log_level` | [Formatted Estimation Tables](@ref estimation_reporting), [Unified Result Plotting](@ref interactive_plotting), [Model Serialization](@ref model_serialization) |

## Data Architecture

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Store indexed macroeconomic time series with dates, `tcode`, and subsetting | `TimeSeriesData`, `with_dates`, `drop_missing`, `subset_data`, `with_vars`, `keep_vars`, `drop_vars`, `rename_vars`, `describe_data`, `diagnose`, `fix` | [Time Series Containers](@ref time_series_data) |
| Compute gap-safe lags, leads, differences, growth, and rolling stats | `lag_data`, `lead_data`, `diff_data`, `compute_growth`, `rolling_stats`, `rolling_corr`, `cumulate_data`, `compute_ratio` | [Time Series Containers](@ref time_series_data) |
| Aggregate, disaggregate, align mixed frequencies, and inspect ragged edges | `aggregate_frequency`, `disaggregate_frequency`, `align_data`, `inspect_ragged_edge`, `trim_ragged_edge`, `extract_balanced`, `pad_horizon` | [Time Series Containers](@ref time_series_data) |
| Register longitudinal panels with lags, FE/FOD transforms, collapsing, and events | `xtset`, `PanelData`, `panel_summary`, `group_data`, `panel_lag`, `add_panel_diff`, `cross_section_at`, `collapse_panel`, `transform_within`, `transform_between`, `transform_fod`, `add_mundlak_means`, `add_event_time`, `make_event_indicators` | [Panel Data Containers](@ref panel_data) |
| Wrap cross-sectional surveys with labels, weights, dummies, and binning | `CrossSectionData`, `obs_id`, `obs_labels`, `with_obs_labels`, `with_weights`, `encode_dummies`, `add_interactions`, `add_polynomials`, `bin_quantiles`, `dropna`, `keeprows`, `validate_for_model` | [Cross-Section Containers](@ref cross_section_data) |
| Convert containers or results via `Tables.jl` and export CSV | `Tables.columns`, `DataFrame`, `write_csv`, `to_matrix`, `to_vector` | [Tabular Interoperability](@ref tables_interoperability) |
| Load bundled US and macro time-series benchmarks | `load_example(:fred_md \| :fred_qd \| :frb_daily \| :us_nsa \| :us_nsa_q \| :mp_shocks \| :denmark \| :gnp_hamilton \| :nile)` | [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets) |
| Load bundled cross-country, micro, causal, spatial, and IO benchmarks | `load_example(:pwt \| :ddcg \| :mpdta \| :grunfeld \| :nls_wages \| :mroz \| :stackloss \| :head_start_rd \| :us_counties \| :bea_io \| :wiod_mrio \| :wiot)` | [Panel Benchmark Datasets](@ref panel_datasets) |
| Apply, compose, or invert FRED codes, scalers, detrenders, and index rebasing | `apply_tcode`, `inverse_tcode`, `apply_filter`, `DataTransform`, `scale_data`, `demean_data`, `detrend_data`, `rebase_index`, `transform_tcode`, `compose_transforms`, `apply_transform`, `invert_transform` | [Stationarity Transformations](@ref stationarity_transforms) |
| Screen, clean, winsorize, or trim macroeconomic outliers | `OutlierDiagnostic`, `detect_outliers`, `clean_outliers`, `winsorize_data`, `trim_data` | [Missing Data Imputation](@ref missing_data_imputation) |
| Diagnose missingness, test MCAR, and run single or Rubin multiple imputation | `diagnose`, `fix`, `diagnose_missing`, `test_mcar`, `impute_data`, `impute_multiple`, `pool_mi`, `test_wald_mi`, `balance_series`, `balance_panel` | [Missing Data Imputation](@ref missing_data_imputation) |
| Simulate univariate ARIMA, trend-cycle, volatility, or regime DGPs | `dgp_arima`, `dgp_trend_cycle`, `dgp_garch_family`, `dgp_sv`, `dgp_regime_switching` | [Time Series Data Generators](@ref dgp_time_series) |
| Simulate multivariate VAR, SVAR, VECM, factor, or LP systems | `dgp_var`, `dgp_nongaussian_var`, `dgp_ssvarma`, `dgp_vecm`, `dgp_dynamic_factors`, `true_var_irf` | [Multivariate System Generators](@ref dgp_multivariate) |
| Simulate cross-section, panel, staggered DiD, or GMM designs | `dgp_cross_section`, `dgp_panel`, `dgp_staggered_did`, `dgp_gmm`, `true_logit_ame` | [Cross-Sectional Causal Generators](@ref dgp_cross_sectional) |

## Univariate Time Series

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Extract smooth trends via Hodrick–Prescott or boosted HP | `filter_hp`, `filter_boosted_hp`, `trend`, `cycle` | [Hodrick-Prescott Filtering](@ref hp_filter) |
| Isolate business-cycle frequencies with band-pass filters | `filter_baxter_king`, `filter_bandpass` | [Band-Pass Filtering](@ref bandpass_filters) |
| Detrend via multi-step forecast-error projections | `filter_hamilton` | [Hamilton Regression Filter](@ref hamilton_filter) |
| Decompose permanent and transitory components parametrically | `filter_beveridge_nelson` | [Beveridge-Nelson Decomposition](@ref beveridge_nelson) |
| Seasonally adjust monthly or quarterly series in pure Julia | `filter_x13`, `seasonal`, `adjusted` | [Seasonal Adjustment](@ref seasonal_adjustment) |
| Compute ACF, PACF, CCF, and portmanteau diagnostics | `acf`, `pacf`, `ccf`, `acf_pacf` | [Autocorrelation Analysis](@ref autocorrelation) |
| Estimate parametric or nonparametric power spectra | `periodogram`, `spectral_density`, `band_power` | [Spectral Density Estimation](@ref spectral_density) |
| Measure squared coherence, phase leads, and transfer gains | `cross_spectrum`, `coherence`, `phase`, `gain` | [Cross-Spectral Analysis](@ref cross_spectral) |
| Fit ARMA/ARIMA models with automatic lag selection | `estimate_ar`, `estimate_arma`, `estimate_arima`, `auto_arima` | [ARIMA Models](@ref arima) |
| Model seasonal autoregressive-moving-average series | `estimate_sarima`, `auto_sarima` | [Seasonal ARIMA Models](@ref sarima) |
| Estimate fractional integration and long-memory persistence | `estimate_arfima`, `test_gph`, `test_local_whittle` | [Fractional Integration Models](@ref arfima) |
| Estimate unobserved-components, Basic Structural, or TVP state-space models and simulate latent draws | `estimate_statespace`, `estimate_local_level`, `estimate_local_linear_trend`, `estimate_basic_structural`, `estimate_tvp_reg`, `kalman_simulation_smoother` | [Unobserved Components Models](@ref unobserved_components) |
| Fit baseline ARCH and GARCH conditional volatility | `estimate_arch`, `estimate_garch` | [Standard GARCH Models](@ref arch_garch) |
| Capture asymmetric leverage in conditional variance | `estimate_egarch`, `estimate_gjr_garch`, `estimate_aparch` | [Asymmetric GARCH Models](@ref asymmetric_garch) |
| Model integrated, component, or fractionally integrated volatility | `estimate_igarch`, `estimate_cgarch`, `estimate_figarch`, `estimate_fiegarch` | [Long-Memory Volatility Models](@ref long_memory_garch) |
| Link daily return volatility to low-frequency macro drivers | `estimate_garch_midas` | [GARCH-MIDAS Models](@ref garch_midas) |
| Sample Bayesian stochastic volatility via Gibbs MCMC | `estimate_sv` | [Stochastic Volatility Models](@ref stochastic_volatility) |
| Estimate discrete threshold or self-exciting autoregressions | `estimate_threshold`, `estimate_setar`, `test_hansen_linearity` | [Threshold Autoregression](@ref threshold_ar) |
| Estimate logistic or exponential smooth-transition dynamics | `estimate_star`, `test_star_linearity` | [Smooth-Transition Autoregression](@ref smooth_transition_ar) |
| Estimate Markov-switching business-cycle regimes | `estimate_ms`, `estimate_ms_ar` | [Markov-Switching Autoregression](@ref markov_switching) |
| Estimate mixed ``I(0)``/``I(1)`` dynamic bounds regressions | `estimate_ardl`, `test_bounds`, `long_run`, `ecm_form` | [Autoregressive Distributed Lag Models](@ref ardl) |
| Estimate asymmetric positive/negative long-run pass-through | `estimate_nardl`, `dynamic_multipliers` | [Nonlinear ARDL Models](@ref nardl) |
| Regress low-frequency targets on high-frequency lag polynomials | `estimate_midas`, `midas_weights` | [MIDAS Regression](@ref midas) |
| Estimate single-equation cointegrating vectors efficiently | `estimate_cointreg` (FMOLS, DOLS, CCR) | [Single-Equation Cointegrating Regression](@ref cointegrating_regression) |
| Compute RMSE, MAE, MAPE, and Theil forecast scores | `forecast_evaluate` | [Point Forecast Accuracy](@ref forecast_accuracy) |
| Test equal predictive ability across competing models | `test_diebold_mariano`, `test_clark_west` | [Predictive Accuracy Comparison](@ref predictive_ability_tests) |
| Audit forecast unbiasedness and encompassing | `test_mincer_zarnowitz`, `test_encompassing` | [Forecast Calibration](@ref forecast_calibration) |
| Combine multiple competing point forecasts optimally | `combine_forecasts` | [Forecast Combination](@ref forecast_combination) |

## Multivariate Time Series

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Estimate frequentist reduced-form VAR systems | `estimate_var`, `select_lag_order`, `is_stationary` | [Reduced-Form Vector Autoregression](@ref var) |
| Estimate Bayesian VARs with Minnesota or GLP priors | `estimate_bvar`, `optimize_hyperparameters_glp`, `posterior_mean_model` | [Bayesian Vector Autoregression](@ref bvar) |
| Generate scenario forecasts under future path constraints | `conditional_forecast` | [Conditional VAR Forecasting](@ref conditional_forecasting) |
| Allow drifting VAR parameters and stochastic volatility | `estimate_tvpvar` | [Time-Varying Parameter VAR](@ref tvp_var) |
| Estimate joint monthly-quarterly state-space BVARs | `estimate_mfvar` | [Mixed-Frequency Bayesian VAR](@ref mf_var) |
| Model tail interdependencies across conditional quantiles | `estimate_qvar` | [Quantile Vector Autoregression](@ref quantile_var) |
| Estimate cointegrated vector error-correction systems | `estimate_vecm`, `select_vecm_rank`, `test_beta_restriction` | [Vector Error Correction Models](@ref vecm) |
| Identify permanent and transitory shocks in cointegrated systems | `identify_svec` | [Structural VECM](@ref svec) |
| Estimate dynamic multivariate feedback in short panels | `estimate_pvar`, `estimate_pvar_feols`, `select_pvar_lags` | [Dynamic Panel VAR](@ref panel_var) |
| Identify SVARs via Cholesky, long-run, or AB zero restrictions | `identify_cholesky`, `identify_long_run`, `estimate_svar` | [Zero-Restriction SVAR](@ref svar_zero_restrictions) |
| Identify SVARs via sign, zero-and-sign, or penalty restrictions | `identify_sign`, `identify_arias`, `identify_uhlig`, `median_target` | [Sign-Restricted SVAR](@ref svar_sign_restrictions) |
| Impose historical narrative restrictions or prior-robust bands | `identify_narrative`, `identify_robust_bayes` | [Narrative Sign Restrictions](@ref svar_narrative_restrictions) |
| Identify shocks with external instruments and weak-IV bands | `identify_proxy`, `proxy_ar_band` | [Proxy SVAR](@ref svar_proxy) |
| Identify news or business-cycle shocks maximizing FEVD share | `identify_max_share` | [Max-Share FEVD Identification](@ref svar_max_share) |
| Identify SVARs from independent non-Gaussian innovations | `identify_fastica`, `identify_jade`, `identify_student_t`, `estimate_lms_svar`, `identify_gmm_moments` | [Non-Gaussian SVAR](@ref svar_nongaussian) |
| Identify SVARs from variance regimes or time-varying volatility | `identify_markov_switching`, `identify_garch`, `identify_smooth_transition`, `estimate_sv_svar` | [Heteroskedasticity-Based SVAR](@ref svar_heteroskedastic) |
| Estimate causal invertible or non-invertible (non-fundamental) SVARMA systems | `estimate_svarma`, `blaschke_representations`, `test_fundamentalness` | [Non-Fundamental SVARMA](@ref svarma) |
| Compute dynamic impulse responses across multivariate models | `irf`, `joint_band` | [Impulse Response Analysis](@ref impulse_responses) |
| Compute forecast error variance shares across models | `fevd`, `generalized_fevd` | [Forecast Error Variance Decomposition](@ref variance_decomposition) |
| Attribute historical realizations to identified shocks | `historical_decomposition`, `contribution`, `verify_decomposition` | [Historical Shock Decomposition](@ref historical_decomposition) |
| Estimate direct horizon-by-horizon linear local projections | `estimate_lp` | [Linear Local Projections](@ref lp_standard) |
| Estimate external-instrument local projections with weak-IV sets | `estimate_lp_iv`, `lp_iv_ar_band` | [Instrumental Variable Local Projections](@ref lp_iv) |
| Estimate expansion-versus-recession state-dependent LPs | `estimate_state_lp`, `estimate_transition_params` | [State-Dependent Local Projections](@ref lp_state_dependent) |
| Estimate penalized B-spline smooth local projections | `estimate_smooth_lp` | [Smooth Local Projections](@ref lp_smooth) |
| Estimate IPW and doubly robust propensity-score LPs | `estimate_propensity_lp`, `estimate_doubly_robust_lp` | [Propensity-Score Local Projections](@ref lp_propensity) |
| Estimate structural local projections with joint SVAR identification | `estimate_structural_lp` | [Structural Local Projections](@ref lp_structural) |
| Extract static principal-component macro factors | `estimate_factors`, `select_factors` | [Static Factor Models](@ref static_factors) |
| Extract dynamic state-space factors via two-step or EM Kalman | `estimate_dynamic_factors`, `select_dynamic_factors` | [Dynamic Factor Models](@ref dynamic_factors) |
| Estimate spectral, one-sided FHLZ, ``I(1)``, or TV-GDFM panels | `estimate_gdfm`, `estimate_gdfm_fhlz`, `estimate_gdfm_i1`, `estimate_tv_gdfm`, `estimate_structural_dfm` | [Generalized Dynamic Factor Models](@ref generalized_dfm) |
| Extract location and tail-scale quantile factors and Growth-at-Risk | `estimate_qfm`, `select_qfm_factors`, `estimate_panel_qfm`, `growth_at_risk` | [Quantile Factor Models](@ref quantile_factors) |
| Augment VARs with latent factors for large-panel IRFs | `estimate_favar`, `estimate_qfavar` | [Factor-Augmented VAR](@ref favar) |
| Nowcast current-quarter targets with mixed-frequency DFMs | `estimate_nowcast_dfm`, `nowcast` | [Dynamic Factor Nowcasting](@ref nowcast_dfm) |
| Nowcast current-quarter targets with large mixed-frequency BVARs | `estimate_nowcast_bvar`, `nowcast` | [Mixed-Frequency BVAR Nowcasting](@ref nowcast_bvar) |
| Nowcast via parsimonious monthly-to-quarterly bridge equations | `estimate_nowcast_bridge`, `nowcast` | [Bridge Equation Nowcasting](@ref nowcast_bridge) |
| Decompose nowcast revisions into individual data-release news | `nowcast_news` | [Nowcast News Decomposition](@ref nowcast_news) |
| Model constant or dynamic conditional asset correlations | `estimate_ccc`, `estimate_dcc`, `correlations` | [Conditional Correlation GARCH](@ref dcc_garch) |
| Model multivariate covariance spillovers via BEKK GARCH | `estimate_bekk`, `covariances` | [BEKK Covariance GARCH](@ref bekk_garch) |

## Regression Econometrics

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Fit OLS or WLS with HC, cluster, Conley, or wild bootstrap SEs | `estimate_reg`, `wild_cluster_bootstrap`, `conley_se`, `vif` | [Least Squares Regression](@ref ols_wls) |
| Fit 2SLS/LIML/Fuller IV with weak-instrument inference | `estimate_iv`, `test_anderson_rubin` | [Instrumental Variables Regression](@ref instrumental_variables) |
| Estimate conditional quantile slopes across multiple ``\tau`` | `estimate_qreg` | [Quantile Regression](@ref quantile_regression) |
| Fit ridge, lasso, elastic-net, or automated variable selection | `estimate_ridge`, `estimate_lasso`, `estimate_elastic_net`, `select_variables` | [Penalized Regression](@ref penalized_regression) |
| Fit M (Huber, Tukey bisquare) or fast-S MM outlier-resistant linear regressions | `estimate_robust` | [Outlier-Robust Regression](@ref robust_regression) |
| Estimate multi-equation SUR and 3SLS linear systems | `estimate_sur`, `estimate_3sls` | [Simultaneous Equation Systems](@ref equation_systems) |
| Model binary outcomes with logit, probit, and marginal effects | `estimate_logit`, `estimate_probit`, `marginal_effects`, `odds_ratio` | [Binary Choice Models](@ref binary_choice) |
| Model ordered categorical outcomes and parallel-lines tests | `estimate_ologit`, `estimate_oprobit`, `test_brant` | [Ordered Choice Models](@ref ordered_choice) |
| Model unordered multinomial or rationally inattentive choice | `estimate_mlogit`, `estimate_ri_logit`, `test_hausman_iia`, `test_ri_iia` | [Multinomial Choice Models](@ref multinomial_choice) |
| Fit censored Tobit regressions with corner outcomes | `estimate_tobit` | [Censored Regression Models](@ref censored_regression) |
| Fit truncated-sample maximum-likelihood regressions | `estimate_truncreg` | [Truncated Regression Models](@ref truncated_regression) |
| Correct endogenous sample selection via Heckman two-step or ML | `estimate_heckman` | [Sample Selection Models](@ref sample_selection) |
| Model count outcomes with Poisson, NegBin, and overdispersion tests | `estimate_poisson`, `estimate_negbin`, `test_dispersion`, `incidence_rate_ratio` | [Count Data Regression](@ref count_regression) |
| Estimate static FE, RE, FD, Between, CRE, or HDFE panel regressions | `estimate_panel_reg`, `absorb_fe` | [Static Linear Panel Models](@ref static_panel) |
| Estimate panel FE-2SLS, RE-2SLS, and Hausman–Taylor IV | `estimate_panel_iv` | [Panel Instrumental Variables](@ref panel_iv) |
| Estimate dynamic panels with Arellano–Bond or Blundell–Bond GMM | `estimate_panel_reg` (`:ab`, `:bb`) | [Dynamic Panel GMM](@ref dynamic_panel_gmm) |
| Estimate heterogeneous-slope macro panels via PMG, MG, or DFE | `estimate_pmg`, `estimate_panel_cointreg` | [Pooled Mean Group Models](@ref pooled_mean_group) |
| Estimate fixed- and random-effects panel binary choice | `estimate_panel_logit`, `estimate_panel_probit` | [Panel Binary Choice Models](@ref panel_binary_choice) |
| Estimate staggered DiD with heterogeneity-robust estimators | `estimate_did`, `bacon_decomposition`, `sensitivity_honest_did` | [Staggered Difference-in-Differences](@ref difference_in_differences) |
| Estimate dynamic causal paths via event-study and LP-DiD | `estimate_did_event_study`, `estimate_did_lp` | [Event-Study Local Projections](@ref event_study_lp) |
| Estimate sharp and fuzzy regression discontinuity treatment effects | `estimate_rdd` | [Regression Discontinuity Designs](@ref regression_discontinuity) |
| Estimate nonlinear models from analytic moment conditions | `estimate_gmm`, `gmm_objective`, `test_hansen_j` | [Generalized Method of Moments](@ref gmm) |
| Estimate structural parameters by simulated moment matching | `estimate_smm` | [Simulated Method of Moments](@ref smm) |
| Construct covariate-adjusted canonical binscatter regressions | `plot_result` (`view=:binscatter`) | [Covariate-Adjusted Binscatter](@ref binscatter) |
| Estimate univariate kernel densities with automatic bandwidths | `estimate_kde` | [Kernel Density Estimation](@ref kernel_density) |
| Estimate nonparametric Nadaraya–Watson, local linear, or LOWESS curves | `estimate_kernel_reg`, `estimate_lowess` | [Local Polynomial Regression](@ref local_polynomial_regression) |
| Build clamped B-spline basis matrices for series regressions | `bspline_basis`, `estimate_reg` | [Spline Series Regression](@ref spline_regression) |

## Hypothesis Testing

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Screen unit roots via ADF, KPSS, PP, DF-GLS, ERS, and Ng–Perron | `unit_root_summary`, `test_adf`, `test_kpss`, `test_pp`, `test_dfgls`, `test_ers`, `test_ng_perron` | [Classical Unit Root Tests](@ref classical_unit_root) |
| Test unit roots allowing structural breaks, Fourier trends, or seasonality | `test_za`, `test_adf_2break`, `test_lm_unitroot`, `test_fourier_adf`, `test_fourier_kpss`, `test_hegy` | [Break-Robust Unit Root Tests](@ref break_unit_root) |
| Test random-walk martingale increments with variance ratios | `test_variance_ratio` | [Variance Ratio Tests](@ref variance_ratio) |
| Detect and date-stamp right-tailed explosive asset bubbles | `test_sadf`, `test_gsadf` | [Explosive Bubble Detection](@ref explosive_bubbles) |
| Test multivariate cointegrating rank with Johansen trace/max-eig | `test_johansen` | [System Cointegration Tests](@ref johansen_cointegration) |
| Test single-equation residual cointegration | `test_engle_granger`, `test_phillips_ouliaris`, `test_park_added` | [Single-Equation Cointegration Tests](@ref residual_cointegration) |
| Test cointegration with regime shifts or parameter instability | `test_gregory_hansen`, `test_hansen_instability` | [Regime-Shift Cointegration Tests](@ref regime_shift_cointegration) |
| Test parameter constancy via Sup-Wald, Chow, CUSUM, and factor breaks | `test_andrews`, `test_chow`, `test_cusum`, `test_cusumsq`, `test_factor_break` | [Parameter Instability Tests](@ref parameter_stability) |
| Date multiple unknown structural breaks via Bai–Perron DP | `test_bai_perron` | [Multiple Structural Break Dating](@ref multiple_break_dating) |
| Run first- and second-generation panel unit-root tests | `panel_unit_root_summary`, `test_llc`, `test_ips`, `test_pesaran_cips`, `test_panic`, `test_moon_perron` | [Panel Unit Root Tests](@ref panel_unit_root) |
| Test panel cointegration and heterogeneous panel causality | `test_pedroni`, `test_kao`, `test_westerlund`, `test_dh_causality` | [Panel Cointegration Tests](@ref panel_cointegration) |
| Diagnose panel FE/RE choice, cross-sectional dependence, and AR | `test_hausman`, `test_pesaran_cd`, `test_wooldridge_ar`, `test_breusch_pagan_lm` | [Panel Regression Diagnostics](@ref panel_dependence_diagnostics) |
| Test residual autocorrelation and Granger causality | `test_ljung_box`, `test_box_pierce`, `test_durbin_watson`, `test_breusch_godfrey`, `test_granger` | [Serial Correlation Diagnostics](@ref serial_correlation_tests) |
| Test conditional and unconditional heteroskedasticity | `test_white`, `test_breusch_pagan`, `test_arch_lm`, `test_sign_bias`, `test_modified_wald` | [Heteroskedasticity Diagnostics](@ref heteroskedasticity_tests) |
| Test univariate/multivariate normality and distributional equality | `normality_summary`, `test_jarque_bera`, `test_mardia`, `test_doornik_hansen`, `test_edf`, `test_bds` | [Distributional Goodness-of-Fit Tests](@ref normality_tests) |
| Test functional form, omitted nonlinearity, and nested LR/LM | `test_reset`, `test_lr`, `test_lm` | [Functional Form Diagnostics](@ref functional_form_tests) |

## Structural Macroeconomics

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Declare models, blocks, agents, auto-FOCs, and constraints | `@model`, `@block`, `@agent`, `Economy`, `@optimize`, `@constraints`, `Presets` | [Macro Modeling Language](@ref dsl_overview) |
| Extend the compiler with custom blocks, traits, or IR passes | `AbstractBlock`, `AbstractBlockCapability`, `AbstractIRPass` | [Custom Model Extensions](@ref extending_blocks) |
| Compute steady states and first-order linear rational-expectations solutions | `steady_state`, `linearize`, `solve(..., Perturbation(; order=1))`, `gensys`, `klein` | [First-Order Linear Perturbation](@ref first_order_perturbation) |
| Compute order 2–3 pruned perturbation solutions and risk adjustments | `solve(..., Perturbation(; order=2 \| 3))`, `pruned_state_space` | [Higher-Order Pruned Perturbation](@ref higher_order_perturbation) |
| Perturb recursive Epstein–Zin preferences for risk premia | `@model`, `@optimize`, `EpsteinZin`, `solve(..., Perturbation(; order=2 \| 3))` | [Recursive Preference Perturbation](@ref epstein_zin_perturbation) |
| Audit ABCD invertibility, fundamentalness, and shock recoverability | `to_abcd`, `check_invertibility`, `shock_recoverability` | [State-Space Invertibility Diagnostics](@ref abcd_invertibility) |
| Solve global nonlinear models with Chebyshev or Smolyak projection | `collocation_solver`, `pfi_solver` | [Spectral Projection Solvers](@ref spectral_projection) |
| Solve global dynamic programs via VFI or DCEGM | `vfi_solver`, `dcegm_solve` | [Discrete Dynamic Programming](@ref discrete_dynamic_programming) |
| Solve occasionally binding constraints such as the ZLB | `occbin_solve`, `occbin_irf` | [Occasionally Binding Constraints](@ref occbin) |
| Solve deterministic nonlinear transition paths under perfect foresight | `transition`, `perfect_foresight` | [Deterministic Perfect Foresight](@ref perfect_foresight) |
| Specify and solve heterogeneous household, firm, or bank blocks | `@agent`, `@block`, `Economy`, `steady_state`, `Presets.krusell_smith`, `Presets.khan_thomas`, `Presets.bewley_banks` | [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks) |
| Compute sequence-space GE Jacobians and HANK impulse responses | `@agent`, `@block`, `Economy`, `economy_ssj_jacobian`, `solve(..., SSJ())`, `Presets.one_asset_hank`, `Presets.two_asset_hank` | [Sequence-Space General Equilibrium](@ref sequence_space_jacobian) |
| Solve HA dynamics via Reiter reduction, Krusell–Smith, or Winberry | `@agent`, `Economy`, `Reiter()`, `KrusellSmith()`, `estimate_winberry` | [Parametric Distribution Dynamics](@ref parametric_density_dynamics) |
| Solve continuous-time HJB–KFE economies and MIT shocks | `@agent`, `@block`, `Economy`, `steady_state`, `transition`, `solve(..., SSJ())`, `Presets.continuous_aiyagari`, `Presets.kmv_two_asset` | [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha) |
| Build Diamond–Mortensen–Pissarides and NK labor-search blocks | `@block`, `Economy`, `cobb_douglas_matching_block`, `drw_matching_block`, `dmp_labor_flow_block`, `dmp_job_creation_block` | [Labor Search Economies](@ref search_matching_labor) |
| Solve Arellano sovereign default and endogenous debt-pricing economies | `EndogenousPricingBlock`, `Economy`, `ArellanoCost`, `sovereign_moments`, `debt_laffer_curve`, `default_event_study` | [Sovereign Default Pricing](@ref sovereign_default) |
| Solve Blanchard perpetual-youth OLG economies | `@model`, `Economy`, `steady_state`, `solve`, `transition`, `Presets.blanchard_olg` | [Perpetual-Youth OLG Models](@ref perpetual_youth_olg) |
| Solve finite-cohort Auerbach–Kotlikoff life-cycle OLG transitions | `@agent`, `@block`, `Economy`, `lifecycle_survival`, `lifecycle_income`, `steady_state`, `transition`, `Presets.lifecycle_olg` | [Finite-Cohort Life-Cycle OLG](@ref lifecycle_olg) |
| Solve steady-state Sims LQG rational-inattention filtering | `solve_ri_kalman`, `RationalInattentionProblem`, `to_state_space` | [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention) |
| Solve multi-block Maćkowiak–Wiederholt GE attention allocation | `@information`, `Shannon`, `solve_mw_attention` | [General-Equilibrium Attention](@ref equilibrium_attention) |
| Solve Afrouzi–Yang dynamic RI transitions and test CG rigidity | `solve_ri_transition`, `estimate_ri`, `test_coibion_gorodnichenko` | [Dynamic Rational Inattention](@ref dynamic_attention) |
| Solve Mankiw–Reis sticky-information cohorts and Whittle likelihood | `@model`, `StickyInformation`, `solve_sticky_info`, `whittle_loglikelihood` | [Sticky-Information Dynamics](@ref sticky_information) |
| Solve exogenous dispersed-information and GE noisy-signal equilibria | `@model`, `DispersedInfo`, `solve_dispersed_info`, `solve_ge_ri` | [Dispersed-Information Equilibrium](@ref dispersed_information) |
| Estimate structural parameters via Kalman MLE, mode, or smoother | `@observe`, `@priors`, `EstimationProblem`, `estimate_mode`, `estimate(..., MLE())`, `smoother` | [State-Space Likelihood Estimation](@ref state_space_likelihood) |
| Sample linear or nonlinear DSGE posteriors via SMC, SMC², or RWMH | `estimate(..., SMC())`, `estimate(..., SMC2())`, `estimate(..., RWMH())`, `particle_smoother` | [Sequential Monte Carlo Estimation](@ref sequential_monte_carlo) |
| Bridge DSGE priors and reduced-form VARs via DSGE-VAR(``\lambda``) | `dsge_var_prior`, `select_dsge_var_lambda`, `estimate(..., DSGEVAR())` | [DSGE-VAR Prior Estimation](@ref dsge_var) |
| Estimate structural models by IRF matching or analytical GMM | `estimate(..., IRFMatching())`, `estimate_irf_matching`, `estimate(..., AnalyticalGMM())` | [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching) |
| Compute McKay–Wolf policy-rule counterfactuals, ZLB paths, modesty tests, and Lucas wedges | `policy_causal_effects`, `counterfactual_rule`, `optimal_policy`, `stack_rules`, `test_modesty`, `lucas_wedge_decomposition`, `apply_behavioral` | [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals) |
| Conduct Barnichon–Mesters optimal policy perturbation tests | `estimate_opp`, `constrained_opp`, `opp_sequence` | [Optimal Policy Perturbations](@ref optimal_policy_perturbations) |
| Perform Caravello–McKay–Wolf multi-model robust counterfactuals | `model_average`, `counterfactual_history`, `spanning_diagnostic` | [Multi-Model Robust Counterfactuals](@ref model_bank_counterfactuals) |

## Input-Output Economics

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Compute Leontief inverse, output multipliers, and demand impacts | `IOData`, `leontief`, `io_multipliers`, `io_impact` | [Leontief Demand-Driven Analysis](@ref leontief_demand) |
| Model supply-side Ghosh propagation and cost-push prices | `ghosh`, `io_price_model` | [Supply-Side Price Pass-Through](@ref ghosh_price_models) |
| Identify key sectors via Rasmussen linkages and hypothetical extraction | `io_linkages`, `key_sectors`, `hypothetical_extraction`, `io_network_stats` | [Sectoral Linkage Analysis](@ref sectoral_linkages) |
| Compute consumption-based environmental and labor footprints | `add_extension!`, `intensities`, `emission_multipliers`, `io_footprint` | [Environmentally Extended Accounts](@ref environmental_accounts) |
| Decompose output or emissions changes across technology and demand | `sda` | [Structural Decomposition Analysis](@ref structural_decomposition) |
| Construct and aggregate multi-regional input-output systems | `region_block`, `io_aggregate`, `bilateral_trade`, `gross_exports` | [Multi-Regional Input-Output Systems](@ref mrio_systems) |
| Decompose gross exports into domestic and foreign value added | `export_decomposition`, `vertical_specialization` | [Global Value Chain Decomposition](@ref gvc_decomposition) |
| Build Baqaee–Farhi production networks and Domar-weight aggregation | `production_network`, `domar_weights`, `baqaee_farhi` | [Macroeconomic Production Networks](@ref baqaee_farhi_aggregation) |
| Solve exact nonlinear CES production-network equilibria | `bf_equilibrium`, `bf_elasticities`, `bf_quadratic` | [Nonlinear Network Equilibrium](@ref nonlinear_network_equilibrium) |
| Decompose markup wedges and allocative efficiency losses | `bf_wedge_decomp`, `bf_misallocation` | [Distorted Network Misallocation](@ref network_misallocation) |
| Load bundled BEA/WIOD tables, download OECD ICIO, WIOD, EXIOBASE 3, and GLORIA archives, and parse IO tables | `load_example(:bea_io \| :wiod_mrio)`, `list_io_sources`, `download_io`, `parse_io`, `parse_icio`, `parse_wiod` | [Official Input-Output Databases](@ref official_io_databases) |
| Balance positive or signed transaction matrices via RAS and GRAS | `ras`, `gras`, `io_balance` | [Biproportional Matrix Balancing](@ref matrix_balancing) |

## Runtime Infrastructure

| Research Task | Entry Points | Manual Page |
|---|---|---|
| Render publication tables across text, LaTeX, and HTML backends | `report`, `set_display_backend`, `with_display_backend` | [Formatted Estimation Tables](@ref estimation_reporting) |
| Extract tidy coefficient tables, long-format arrays, and CSV files | `coeftable`, `coef_table`, `long_table`, `write_csv`, `point_estimate`, `uncertainty_bounds` | [Result Table Extraction](@ref tidy_result_tables) |
| Emit AEA bibliographic citations for fitted models at runtime | `refs` | [Runtime Method Citations](@ref runtime_citations) |
| Generate interactive HTML plots from any model or result struct | `plot_result`, `display_plot` | [Unified Result Plotting](@ref interactive_plotting) |
| Render static publication SVG, PNG, and PDF figures natively | `save_plot`, `render_svg`, `render_png`, `render_pdf` | [Publication Figure Export](@ref publication_figure_export) |
| Save and restore checksummed JLD2 v2 single objects or bundles | `save_model`, `load_model`, `model_info`, `list_bundle_keys` | [Model Serialization](@ref model_serialization) |
| Audit bit-for-bit reproducibility via `ReproManifest` v2 | `manifest`, `has_manifest`, `export_manifest`, `diff_manifests`, `repro_script`, `reproduce` | [Reproducibility Provenance](@ref reproducibility_provenance) |
| Catch typed `MacroModelError` diagnostics and scope log levels | `MacroModelError`, `ConvergenceError`, `DataValidationError`, `get_log_level`, `set_log_level`, `with_log_level` | [Error Taxonomy](@ref error_diagnostics) |
| Call Kalman, HAC/LRV covariance, and dual-safe matrix utilities | `lrvar`, `lrcov`, `varhac`, `newey_west`, `driscoll_kraay`, `white_vcov`, `robust_inv`, `safe_cholesky` | [Linear Algebra Kernels](@ref linear_kalman_kernels) |
| Reparameterize bounded parameters and inspect nonlinear solver kernels | `ParameterTransform`, `to_unconstrained`, `to_constrained`, `transform_jacobian`, `log_jacobian` | [Nonlinear Numerical Solvers](@ref nonlinear_optimization_quadrature) |

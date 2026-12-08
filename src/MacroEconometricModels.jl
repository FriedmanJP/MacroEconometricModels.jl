# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
    MacroEconometricModels

A Julia package for macroeconomic time series analysis, providing tools for:
- Vector Autoregression (VAR) estimation
- Bayesian VAR (BVAR) with Minnesota priors
- Structural identification (Cholesky, sign restrictions, narrative, long-run)
- Impulse Response Functions (IRF)
- Forecast Error Variance Decomposition (FEVD)
- Factor models via Principal Component Analysis
- Local Projections (LP) with various extensions:
  - HAC standard errors (Jordà 2005)
  - Instrumental Variables (Stock & Watson 2018)
  - Smooth IRF via B-splines (Barnichon & Brownlees 2019)
  - State-dependent LP (Auerbach & Gorodnichenko 2013)
  - Propensity Score Matching (Angrist et al. 2018)
- ARIMA/ARMA model estimation, forecasting, and order selection
- Generalized Method of Moments (GMM) estimation

# Quick Start
```julia
using MacroEconometricModels

# Estimate a VAR model
Y = randn(100, 3)
model = estimate_var(Y, 2)

# Compute IRFs with bootstrap confidence intervals
irf_result = irf(model, 20; ci_type=:bootstrap)

# Local Projection IRFs with HAC standard errors
lp_result = estimate_lp(Y, 1, 20; cov_type=:newey_west)
lp_irf_result = lp_irf(lp_result)

# Bayesian estimation
post = estimate_bvar(Y, 2; prior=:minnesota)
```

# References
- Bańbura, M., Giannone, D., & Reichlin, L. (2010). Large Bayesian vector auto regressions.
- Lütkepohl, H. (2005). New Introduction to Multiple Time Series Analysis.
- Rubio-Ramírez, J. F., Waggoner, D. F., & Zha, T. (2010). Structural vector autoregressions.
- Jordà, Ò. (2005). Estimation and Inference of Impulse Responses by Local Projections.
- Stock, J. H., & Watson, M. W. (2018). Identification and Estimation of Dynamic Causal Effects.
- Barnichon, R., & Brownlees, C. (2019). Impulse Response Estimation by Smooth Local Projections.
- Auerbach, A. J., & Gorodnichenko, Y. (2013). Fiscal Multipliers in Recession and Expansion.
- Angrist, J. D., Jordà, Ò., & Kuersteiner, G. M. (2018). Semiparametric Estimates of Monetary Policy Effects.
"""
module MacroEconometricModels

# =============================================================================
# Dependencies
# =============================================================================

using LinearAlgebra
using Random
using Statistics
using DataFrames
using StatsAPI
using StatsAPI: fit, coef, vcov, residuals, predict, fitted, r2, aic, bic, dof, dof_residual, nobs, loglikelihood, confint, stderror, islinear
using Distributions
using SparseArrays
using FFTW
using Dates
using Printf
using Downloads
import SHA
import TOML
using DelimitedFiles
import ForwardDiff
import NLopt
import Optim
import JLD2
import MadNLPCore
import SuiteSparse
import NLPModels
using Logging
import Tables
import resvg_jll
import svg2pdf_jll

# =============================================================================
# Include Source Files (Order Matters)
# =============================================================================

# Core infrastructure
include("core/exceptions.jl")
include("core/utils.jl")
include("core/logging.jl")
# Reproducibility manifest (#345): defines ReproManifest, a field type of
# ImpulseResponse/BVARPosterior, so it must load before those result types.
include("core/repro.jl")
include("core/tolerances.jl")
include("core/ci_defaults.jl")
include("core/types.jl")
include("core/information.jl")
include("core/display.jl")
include("core/kalman.jl")
include("core/kalman_kernel.jl")
include("core/quadrature.jl")
include("math/nonlinear_solve.jl")
include("math/optimize.jl")
include("math/ri_utils.jl")

# Data containers, validation, transforms, panel, summary stats, examples
include("data/types.jl")
include("data/validation.jl")
include("data/transform.jl")
include("data/panel.jl")
include("data/summary_stats.jl")
include("data/examples.jl")

# Simulation DGPs (public user-facing simulators, ex-test/dgp)
include("dgp/dgp_var.jl")
include("dgp/dgp_svar_nongauss.jl")
include("dgp/dgp_univariate.jl")
include("dgp/dgp_cointegration.jl")
include("dgp/dgp_volatility.jl")
include("dgp/dgp_factors.jl")
include("dgp/dgp_gdfm.jl")
include("dgp/dgp_lp.jl")
include("dgp/dgp_micro.jl")
include("dgp/dgp_regime.jl")
include("dgp/dgp_gmm.jl")
include("dgp/dgp_truth.jl")

# Input-Output analysis
include("io/types.jl")
include("io/coefficients.jl")
include("io/multipliers.jl")
include("io/linkages.jl")
include("io/sda.jl")
include("io/ras.jl")
include("io/extraction.jl")

include("io/price.jl")
include("io/impact.jl")
include("io/network.jl")
include("io/environmental.jl")
include("io/mrio.jl")
include("io/baqaee_farhi.jl")
include("io/bf_network.jl")
include("io/bf_equilibrium.jl")
include("io/bf_hessian.jl")
include("io/bf_wedges.jl")
include("io/bf_misalloc.jl")
include("io/download/fetch.jl")
include("io/download/registry.jl")
include("io/download/sources.jl")
include("io/parse.jl")
include("io/show.jl")

# Cross-sectional regression
include("reg/types.jl")
include("reg/covariance.jl")
include("reg/estimation.jl")
include("reg/quantile.jl")
include("reg/rdd.jl")
include("reg/penalized.jl")   # EV-03 (#411): ridge / LASSO / elastic net — after estimation.jl
include("reg/selection.jl")   # EV-04 (#412): stepwise / best-subset / GETS variable selection
include("reg/iv.jl")
include("reg/logit.jl")
include("reg/probit.jl")
include("reg/tobit.jl")        # EV-17 (#425): Tobit (censored) + truncated regression
include("reg/heckman.jl")      # EV-18 (#426): Heckman sample-selection (two-step + MLE)
include("reg/count.jl")        # EV-19 (#427): Poisson / NegBin2 count-data regression
include("reg/robust.jl")       # EV-40 (#448): robust regression — Huber/bisquare M + Yohai MM
include("reg/margins.jl")
include("reg/diagnostics.jl")
include("reg/stability.jl")     # EV-32 (#440): recursive residuals / CUSUM(SQ) / Chow / influence
include("reg/predict.jl")
include("reg/ordered.jl")
include("reg/multinomial.jl")
include("regression/ldv/ri_discrete.jl")

# Systems estimation — SUR / 3SLS (EV-35, #443) — after reg/ (reuses robust_inv,
# _coef_table, _pretty_table, _sig_legend). Greenfield src/system/ module.
include("system/types.jl")
include("system/sur.jl")
include("system/threesls.jl")

# MIDAS regression (EV-01) — after reg/ (reuses robust_inv, _coef_table)
include("midas/weights.jl")
include("midas/types.jl")
include("midas/estimation.jl")
include("midas/forecast.jl")

# ARDL + Pesaran–Shin–Smith bounds test (EV-08, #416) — after reg/ (reuses
# robust_inv, _coef_table). Scaffold extended later by NARDL (EV-09) and PMG (EV-23).
include("ardl/types.jl")
include("ardl/estimation.jl")
include("ardl/bounds.jl")
# Nonlinear ARDL (NARDL, EV-09, #417) — extends the EV-08 scaffold: reuses
# estimate_ardl / long_run / bounds_test on the partial-sum-split design.
include("ardl/nardl.jl")
# Panel ARDL — PMG/MG/DFE (EV-23, #431); included after preg/ so it can reuse
# _panel_cluster_vcov and _hausman_quadratic_form (see the include block below).

# Forecast evaluation & combination (EV-39, #447) — model-agnostic accuracy
# metrics, DM/CW/MZ/encompassing tests, and combination. Reuses newey_west
# (src/core/covariance.jl), robust_inv, _coef_table. plot_result dispatch lives
# in src/plotting/forecast.jl (included later).
include("fceval/types.jl")
include("fceval/metrics.jl")
include("fceval/tests.jl")
include("fceval/combine.jl")

# VAR types and estimation
include("var/types.jl")
include("var/estimation.jl")

# Bayesian estimation
include("bvar/types.jl")
include("bvar/priors.jl")
include("bvar/estimation.jl")

# Statistical tests
include("teststat/types.jl")
include("teststat/critical_values.jl")
include("teststat/helpers.jl")
include("teststat/adf.jl")
include("teststat/kpss.jl")
include("teststat/pp.jl")
include("teststat/za.jl")
include("teststat/ngperron.jl")
include("teststat/andrews.jl")
include("teststat/bai_perron.jl")
include("teststat/johansen.jl")
include("teststat/fourier.jl")
include("teststat/dfgls.jl")
include("teststat/hegy.jl")   # EV-29 (#437): HEGY seasonal unit roots + ERS point-optimal test
include("teststat/lm_unitroot.jl")
include("teststat/adf_2break.jl")
include("teststat/gregory_hansen.jl")

# VECM types and estimation (after johansen.jl for JohansenResult)
include("vecm/types.jl")
include("vecm/estimation.jl")

include("teststat/stationarity.jl")
include("teststat/convenience.jl")
include("teststat/show.jl")
include("teststat/normality.jl")
include("teststat/edf.jl")   # EV-26 (#434): EDF goodness-of-fit battery (KS/Lilliefors/CvM/AD/Watson)
include("teststat/portmanteau.jl")

# Structural identification
include("core/identification.jl")
include("core/ab.jl")   # SID-13 AB-model ML; after identification.jl (check_identification)
include("vecm/svec.jl")  # SID-16 SVEC; after VECM types + estimate_svar
include("core/maxshare.jl")  # SID-12 max-share; after identification.jl (compute_Q, cholesky)
include("core/uhlig.jl")

# Non-Gaussian identification (shared helpers first)
include("nongaussian/shared.jl")
include("nongaussian/ica.jl")
include("nongaussian/ml.jl")
include("nongaussian/lms.jl")
include("nongaussian/hypothesis.jl")
include("nongaussian/heteroskedastic.jl")
include("nongaussian/gmm.jl")
include("nongaussian/tvv_common.jl")
include("nongaussian/lewis_tvv.jl")
include("nongaussian/sv_svar.jl")
include("nongaussian/tests.jl")

# Bayesian utilities (after bayesian + identification)
include("bvar/utils.jl")
include("bvar/tvpvar.jl")   # T250 (#349): Primiceri TVP-VAR-SV / Cogley-Sargent SV-BVAR
include("bvar/glp.jl")      # T252 (#351): GLP (2015) hierarchical hyperparameter optimization
include("bvar/mfvar.jl")    # T251 (#350): Schorfheide-Song mixed-frequency VAR

# Conditional forecasting / scenario analysis (needs VAR + BVAR + identification)
include("var/conditional_forecast.jl")

# Factor models
include("factor/kalman.jl")
include("factor/static.jl")
include("factor/dynamic.jl")
include("factor/generalized.jl")
include("factor/quantile.jl")

# Spectral analysis and ACF/PACF
include("spectral/types.jl")
include("spectral/windows.jl")
include("spectral/acf.jl")
include("spectral/estimation.jl")
include("spectral/cross.jl")
include("spectral/diagnostics.jl")
include("spectral/filtering.jl")
include("spectral/show.jl")

include("factor/fhlz.jl")
include("factor/selection.jl")
include("factor/tv_gdfm.jl")
include("factor/structural.jl")

# FAVAR types and estimation (after factor models, before nowcast)
include("favar/types.jl")
include("favar/estimation.jl")

# Panel unit root tests (after factor models for estimate_factors + adf_test)
include("teststat/panic.jl")
include("teststat/pesaran_cips.jl")
include("teststat/moon_perron.jl")
# First-generation panel unit root tests (EV-20, #428) — after panic.jl for
# _panel_to_matrix and after adf/pp for the per-unit tests. llc.jl first (it
# defines _interp_clamped / _cs_demean reused by the others).
include("teststat/llc.jl")
include("teststat/ips.jl")
include("teststat/breitung_panel.jl")
include("teststat/fisher_panel.jl")
include("teststat/hadri.jl")
# Panel cointegration tests (EV-21, #429). pedroni.jl first: it defines the
# shared helpers (_panel_coint_data / _stata_lrv / _resid_ols / _coint_det)
# reused by kao/westerlund. fisher_johansen reuses johansen_test (above).
include("teststat/pedroni.jl")
include("teststat/kao.jl")
include("teststat/westerlund.jl")
include("teststat/fisher_johansen.jl")
# Dumitrescu-Hurlin panel Granger non-causality test (EV-24, #432). Self-contained
# per-unit Wald (reuses robust_inv + PanelData); show in teststat/show.jl.
include("teststat/dumitrescu_hurlin.jl")
include("teststat/factor_break.jl")
# Equality-of-distribution + rank-correlation "Basic statistics" battery (EV-34, #442).
# rank_correlation.jl first (defines _tiedrank used by equality.jl); both reuse
# CrossSectionData/PanelData column lookup.
include("teststat/rank_correlation.jl")
include("teststat/equality.jl")
# Explosive / rational-bubble detection (EV-30, #438). Right-tailed sup-ADF:
# SADF (Phillips-Wu-Yu 2011) / GSADF (Phillips-Shi-Yu 2015) with BSADF date-stamping.
include("teststat/bubble.jl")

# Nowcasting (after factor models for Kalman filter reuse)
include("nowcast/types.jl")
include("nowcast/kalman_missing.jl")
include("nowcast/dfm.jl")
include("nowcast/bvar_nowcast.jl")
include("nowcast/bridge.jl")
include("nowcast/news.jl")
include("nowcast/forecast.jl")

# Structural Macro DSL & Multi-Level IR (DSL-01 #997, DSL-02 #998)
include("structural/dsl/protocols.jl")
include("structural/dsl/ir.jl")
include("structural/dsl/tape_kernel.jl")
include("structural/dsl/symbolic_foc.jl")
include("structural/dsl/passes.jl")
include("structural/dsl/block_macro.jl")
include("structural/dsl/agent_macro.jl")

# DSGE models
include("dsge/ir.jl")             # ModelSpec + IR first — solution structs in types.jl hold ModelSpec
include("dsge/types.jl")          # solution structs; ModelSpec lives in dsge/ir.jl
include("dsge/constraints.jl")
include("dsge/display.jl")
include("dsge/parser.jl")
include("dsge/steady_state.jl")
include("dsge/linearize.jl")
include("dsge/qz_solve.jl")
include("dsge/sparse_klein.jl")   # T270 (#369): sparse/structured linear path
include("dsge/gensys.jl")
include("dsge/determinacy.jl")   # T268 (#367): determinacy-region mapping
include("dsge/blanchard_kahn.jl")
include("dsge/klein.jl")
include("dsge/derivatives.jl")
include("dsge/sylvester.jl")
include("dsge/perturbation.jl")
include("dsge/pruned_state_space.jl")   # T269 (#368): pruned state-space object
include("dsge/quadrature.jl")
include("dsge/projection.jl")
include("dsge/pfi.jl")
include("dsge/anderson.jl")
include("dsge/vfi_smolyak.jl")   # Smolyak grid + collocation interpolant for VFI (#817)
include("dsge/vfi.jl")
include("dsge/perfect_foresight.jl")
include("dsge/madnlp_solvers.jl") # Built-in GPL-3.0-compatible MadNLPCore + SuiteSparse constrained solvers (#930, #944)
include("dsge/occbin.jl")

# GMM
include("gmm/transforms.jl")
include("gmm/gmm.jl")
include("gmm/smm.jl")

# ARIMA
include("arima/types.jl")
include("arima/kalman.jl")
include("arima/estimation.jl")
include("arima/forecast.jl")
include("arima/selection.jl")
include("arima/arfima.jl")   # EV-13 (#421): ARFIMA + GPH + local Whittle
include("arima/sarima.jl")   # T242 (#341): multiplicative seasonal ARIMA

# Public linear-Gaussian state-space module — thin wrapper over the core Kalman kernel
include("statespace/types.jl")      # EV-37 (#445): StateSpaceModel + AbstractStateSpaceModel
include("statespace/estimation.jl") # EV-37 (#445): PED-MLE, filter/smoother driver, TVP reg
include("statespace/api.jl")        # EV-37 (#445): forecast (state recursion + variance accumulation)

# X-13ARIMA-SEATS internal (before filters for X13FilterResult)
include("x13/types.jl")
include("x13/linalg.jl")
include("x13/lmdif.jl")
include("x13/armafilter.jl")
include("x13/likelihood.jl")
include("x13/henderson.jl")
include("x13/seasonalma.jl")
include("x13/polynomials.jl")
include("x13/spectrum.jl")
include("x13/estimate.jl")
include("x13/automodel.jl")
include("x13/regression.jl")
include("x13/transform.jl")
include("x13/outliers.jl")
include("x13/forecast.jl")
include("x13/x11.jl")
include("x13/seats.jl")
include("x13/api.jl")

# Time Series Filters (after ARIMA for beveridge_nelson, after teststat for boosted_hp ADF)
include("filters/types.jl")
include("filters/hp.jl")
include("filters/hamilton.jl")
include("filters/beveridge_nelson.jl")
include("filters/baxter_king.jl")
include("filters/boosted_hp.jl")
include("filters/x13.jl")

# ARCH models
include("arch/types.jl")
include("arch/estimation.jl")
include("arch/forecast.jl")
include("teststat/arch_diagnostics.jl")

# GARCH models
include("garch/types.jl")
include("garch/distributions.jl")
include("garch/estimation.jl")
include("garch/forecast.jl")
include("garch/diagnostics.jl")
include("garch/midas.jl")   # EV-02 (#410): GARCH-MIDAS long/short-run volatility components
include("garch/figarch.jl") # EV-14 (#422): FIGARCH/FIEGARCH fractionally-integrated volatility
# EV-28 (#436): BDS independence test — placed here so the AbstractARIMAModel /
# AbstractVolatilityModel residual dispatches see their (already-defined) types.
include("teststat/bds.jl")

# Multivariate GARCH (EV-16, #424): CCC / DCC / BEKK — reuse univariate estimate_garch margins
include("mgarch/types.jl")
include("mgarch/ccc.jl")
include("mgarch/dcc.jl")
include("mgarch/bekk.jl")
include("mgarch/forecast.jl")

# Stochastic Volatility models
include("sv/types.jl")
include("sv/estimation.jl")
include("sv/forecast.jl")

# --- Nonlinear time series (threshold/SETAR; STAR & Markov switching extend this) ---
include("nonlinear/types.jl")
include("nonlinear/threshold.jl")
include("nonlinear/star.jl")   # EV-06: smooth-transition (STAR/LSTR1/LSTR2/ESTR)
include("nonlinear/markov_switching.jl")  # EV-07: Markov-switching regression / MS-AR

# --- Nonparametric regression & density (EV-33, #441) ---
include("nonparametric/types.jl")
include("nonparametric/density.jl")
include("nonparametric/kernel_reg.jl")
include("nonparametric/lowess.jl")
include("nonparametric/show.jl")

# Model comparison tests (LR, LM)
include("teststat/model_comparison.jl")

# Granger causality tests
include("teststat/granger.jl")

# Panel VAR
include("pvar/types.jl")
include("pvar/transforms.jl")
include("pvar/instruments.jl")
include("pvar/estimation.jl")
include("pvar/analysis.jl")
include("pvar/bootstrap.jl")
include("teststat/pvar_hansen_j.jl")
include("teststat/pvar_mmsc.jl")
include("teststat/pvar_lag_selection.jl")

# Panel Regression (FE/RE/FD/Between/CRE, IV, Logit, Probit)
include("preg/types.jl")
include("teststat/pvar_ar_test.jl")   # after preg/types (needs PanelRegModel), before preg/estimation (calls _pvar_ar_stats)
include("preg/covariance.jl")
include("preg/prais.jl")           # EV-25 (#433): Prais-Winsten AR(1) FGLS transform (used by estimation.jl)
include("preg/hdfe.jl")            # T272 (#371): HDFE absorption by alternating projections (used by estimation.jl)
include("preg/estimation.jl")
include("preg/tests.jl")
include("preg/iv.jl")
include("preg/predict.jl")
include("preg/logit.jl")
include("preg/probit.jl")
include("preg/margins.jl")
include("preg/display.jl")

# Wild cluster bootstrap (T243, #342) — after reg/ AND preg/ (dispatches on both
# RegModel and PanelRegModel, and reuses the preg within-transform helpers).
include("reg/wildboot.jl")
include("reg/anderson_rubin.jl")   # T244 (#343): weak-IV-robust AR test + confidence set

# Panel ARDL — PMG / MG / DFE (EV-23, #431). After preg/ (reuses _panel_cluster_vcov,
# _hausman_quadratic_form) and after ardl/estimation.jl (reuses estimate_ardl for MG).
include("ardl/pmg.jl")

# Panel Quantile Regression with Interactive Quantile Factor Effects (QFM-06, #888)
include("factor/quantile_panel.jl")

# QFM Distributional Forecasting & Growth-at-Risk (QFM-07, #889)
include("factor/quantile_forecast.jl")

# Covariance estimators
include("core/covariance.jl")

# Long-run variance toolkit (EV-12: lrvar/lrcov/lrcov_oneside/varhac)
include("core/lrvar.jl")

# Single-equation cointegrating regression (EV-10, #418) — FMOLS/CCR/DOLS.
# Reuses the EV-12 LRV toolkit (lrcov/lrcov_oneside) and reg display (_coef_table).
# Scaffold extended later by EV-11 (stability/spurious tests) and EV-22 (panel cointreg).
include("cointreg/types.jl")
include("cointreg/fmols.jl")
include("cointreg/ccr.jl")
include("cointreg/dols.jl")
# Panel cointegrating regression (EV-22, #430) — panel FMOLS/DOLS (group-mean + pooled).
# Aggregation-only layer: reuses estimate_cointreg per unit + the EV-12 LRV toolkit.
include("cointreg/panel.jl")

# Residual-based / parameter-stability cointegration tests (EV-11) — after cointreg
# (Hansen/Park consume CointRegModel) and after core/lrvar.jl (EV-12 long-run variance).
include("teststat/engle_granger.jl")
include("teststat/phillips_ouliaris.jl")
include("teststat/hansen_instability.jl")
include("teststat/park_added.jl")
include("teststat/variance_ratio.jl")   # EV-27 (#435): variance-ratio / random-walk tests

# Local Projections
include("lp/types.jl")
include("lp/core.jl")
include("lp/iv.jl")
include("lp/smooth.jl")
include("lp/state.jl")
include("lp/propensity.jl")
include("lp/forecast.jl")
include("lp/weak_iv.jl")   # T245 (#344): MOP effective F + horizon-wise AR bands for LP-IV

# Difference-in-Differences / Event Study LP
include("did/types.jl")
include("did/cluster.jl")
include("did/twfe.jl")
include("did/callaway_santanna.jl")
include("did/event_study.jl")
include("did/lpdid.jl")
include("did/diagnostics.jl")
include("did/sun_abraham.jl")
include("did/bjs.jl")
include("did/did_multiplegt.jl")
include("did/honest_did.jl")
include("did/estimation.jl")

# Innovation accounting (after LP types for lp_irf support)
include("core/bootstrap_schemes.jl")   # T271 (#370): wild/block resampling + Kilian bias correction
include("core/irf.jl")
include("core/fevd.jl")
include("core/hd.jl")
include("nongaussian/lanne_luoto_gmm.jl")

# Non-fundamental Strong SVARMA core (NGID-05, #905; after irf + fevd + hd)
include("svarma/types.jl")
include("svarma/schur_filter.jl")
include("svarma/blaschke.jl")
include("svarma/gmm_2sls.jl")
include("svarma/ml.jl")
include("svarma/tests.jl")

# VECM analysis and forecasting (after irf + fevd + hd)
include("vecm/forecast.jl")
include("vecm/analysis.jl")
include("vecm/granger.jl")

# FAVAR analysis and forecast (after irf + fevd + hd)
include("favar/analysis.jl")
include("favar/forecast.jl")
include("var/qvar.jl")
include("favar/qfavar.jl")
include("factor/gdfm_i1.jl")
include("factor/bandpass.jl")

# LP-FEVD (after irf + fevd)
include("lp/fevd.jl")

# DSGE simulation, IRF/FEVD bridge (after var/irf.jl, var/fevd.jl, lp/fevd.jl)
include("dsge/simulation.jl")
include("dsge/analytical.jl")
include("dsge/pruning.jl")

# DSGE estimation (after estimate_var, irf, estimate_gmm)
include("dsge/estimation.jl")

# DSGE Bayesian estimation (after estimation.jl, needs ModelSpec, solve, ParameterTransform)
include("dsge/prefilter.jl")
include("dsge/bayes_types.jl")
include("dsge/priors.jl")
include("dsge/kalman_dsge.jl")
include("dsge/particle_filter.jl")
include("dsge/smc.jl")
include("dsge/bayes_estimation.jl")
include("dsge/mcmc_diagnostics.jl")
include("dsge/identification.jl")
include("dsge/smoother.jl")
include("dsge/hd.jl")

# Heterogeneous Agent DSGE (after dsge/types.jl and dsge/hd.jl)
include("dsge/heterogeneous/types.jl")
include("dsge/heterogeneous/adaptive_grid.jl")
include("dsge/heterogeneous/egm.jl")
include("dsge/heterogeneous/individual_vfi.jl")
include("dsge/heterogeneous/distribution.jl")
include("dsge/heterogeneous/grid_check.jl")
include("dsge/heterogeneous/steady_state.jl")
include("dsge/heterogeneous/two_asset_ge.jl")
include("dsge/heterogeneous/krusell_smith.jl")
include("dsge/heterogeneous/ssj.jl")
include("dsge/heterogeneous/blocks.jl")
include("dsge/heterogeneous/dcegm.jl")
include("dsge/heterogeneous/reiter.jl")
include("dsge/heterogeneous/winberry.jl")
include("dsge/heterogeneous/examples.jl")
include("dsge/heterogeneous/firms.jl")
include("dsge/heterogeneous/parser.jl")
include("dsge/heterogeneous/display.jl")
include("dsge/heterogeneous/analysis.jl")
include("dsge/heterogeneous/estimation.jl")

# Overlapping generations (Blanchard 1985 perpetual youth)
include("olg/blanchard.jl")
include("olg/lifecycle.jl")

# Continuous-time heterogeneous agents (Achdou et al. 2022)
include("ct/continuous_aiyagari.jl")
include("ct/two_asset.jl")
include("dsge/family_facades.jl")   # G-14 irf/fevd/simulate after family types
include("dsge/heterogeneous/intermediary.jl")  # G-19 Bewley Banks (after _path_to_irf)
include("dsge/abcd.jl")                         # ABCD-01 (#909): canonical ABCD representation
include("dsge/abcd_riccati.jl")                 # ABCD-03 (#911): Hansen-Sargent DARE innovations representation
include("dsge/abcd_var.jl")                     # ABCD-04 (#912): shock recoverability, population VAR, 3-way IRF audit
include("dsge/abcd_search.jl")                  # ABCD-05 (#913): observable-set invertibility search
include("dsge/dsge_var.jl")                     # ABCD-06 (#914): Del Negro-Schorfheide Bayesian DSGE-VAR(λ)
include("structural/ri/types.jl")
include("structural/ri/lqg_solver.jl")
include("structural/ri/dynamic.jl")
include("structural/ri/multiblock.jl")
include("structural/ri/state_space.jl")
include("structural/ri/diagnostics.jl")
include("structural/dsl/solvers.jl")

# Policy counterfactuals (Barnichon-Mesters OPP, McKay-Wolf, CMW model bank)
include("counterfactual/types.jl")
include("counterfactual/rules.jl")
include("counterfactual/loss.jl")
include("counterfactual/kernel.jl")
include("counterfactual/empirical.jl")
include("counterfactual/forecast.jl")
include("counterfactual/irf_target.jl")
include("counterfactual/model_dsge.jl")
include("counterfactual/model_ha.jl")
include("counterfactual/behavioral.jl")
# Pillar 8 Unified Agent Blocks, Typed Solvers & Presets Library (DSL-03, #999)
include("structural/dsl/agent_blocks.jl")
include("structural/dsl/agent_solvers.jl")
include("structural/presets/Presets.jl")
# Pillar 8 Orthogonal Empirical Layer: @priors, @observe & EstimationProblem (DSL-04, #1000)
include("structural/estimation/priors.jl")
include("structural/estimation/observation.jl")
include("structural/estimation/problem.jl")
include("counterfactual/counterfactual.jl")
include("counterfactual/optimal_policy.jl")
include("counterfactual/moments.jl")
include("counterfactual/opp.jl")
include("counterfactual/constrained.jl")
include("counterfactual/opp_sequence.jl")
include("counterfactual/model_bank.jl")
include("counterfactual/historical.jl")
include("counterfactual/diagnostics.jl")
include("counterfactual/show.jl")

# Domain CI defaults dispatch (after all model/result types, before display/tables/plotting)
include("core/ci_dispatch.jl")

# Display (after all types)
include("summary.jl")

# Tables.jl source interface + tidy exports (after all result types are defined)
include("core/tables.jl")

# Per-type reproduce() methods (RSER-13 / #786): after every result type.
include("core/repro_methods.jl")

# Versioned result serialization (#347): dispatches on every result type, so it
# loads after they are all defined.
include("core/serial.jl")

# Data conversion and estimation dispatch wrappers (after all estimation functions)
include("data/convert.jl")

# Data filtering (after convert.jl, needs to_vector + all filter functions + group_data)
include("data/filter.jl")

# Plotting (after all types — inline D3.js rendering, no extra dependencies)
include("plotting/types.jl")
include("plotting/font_metrics.jl")
include("plotting/scene.jl")
include("plotting/svg_core.jl")
include("plotting/render.jl")
include("plotting/svg_panels_a.jl")
include("plotting/svg_panels_b.jl")
include("plotting/svg_compose.jl")
include("plotting/raster.jl")
include("plotting/helpers.jl")
include("plotting/irf.jl")
include("plotting/fevd.jl")
include("plotting/hd.jl")
include("plotting/filters.jl")
include("plotting/structural/ri.jl")
include("plotting/forecast.jl")
include("plotting/models.jl")
include("plotting/nowcast.jl")
include("plotting/did.jl")
include("plotting/reg.jl")
include("plotting/midas.jl")
include("plotting/penalized.jl")   # EV-03 (#411): coefficient-path / CV-curve plots
include("plotting/spectral.jl")
include("plotting/io.jl")
include("plotting/nonlinear.jl")
include("plotting/nonparametric.jl")   # EV-33 (#441): kernel density / kernel-reg / LOWESS scatter+fit
include("plotting/ardl.jl")          # EV-09 (#417): NARDL dynamic-multiplier plots
include("plotting/mgarch.jl")        # EV-16 (#424): MGARCH conditional-correlation & covariance-heatmap plots
include("plotting/teststat.jl")      # EV-30 (#438): SADF/GSADF bubble monitor (BSADF vs 95% CV, shaded episodes)

# --- PLT plotting overhaul — Wave-2/3 dispatch files (PLT-NN = #(462+NN)) ------
# Data-analysis + diagnostics views (Batch D/E, PLT-20..28)
include("plotting/timeseries.jl")      # PLT-20 (#482): TimeSeriesData analysis views
include("plotting/panel.jl")           # PLT-21 (#483): PanelData analysis views
include("plotting/crosssection.jl")    # PLT-22 (#484): CrossSectionData plotting (first dispatch)
include("plotting/binscatter.jl")      # PLT-23 (#485): quantile-binned scatter (+FWL controls)
include("plotting/diagnostics.jl")     # PLT-24 (#486): generic residual-diagnostics view
include("plotting/arima.jl")           # PLT-25 (#487): ARIMA fit/resid/roots + IC grid
include("plotting/mcmc.jl")            # PLT-26 (#488): MCMC trace/density/running/acf
include("plotting/bayes.jl")           # PLT-27 (#489): prior/posterior & predictive checks
include("plotting/bayesfan.jl")        # PLT-28 (#490): Bayesian nested-fan band upgrades
# New-dispatch families (Batch F, PLT-29..38)
include("plotting/pvar.jl")            # PLT-29 (#491): PVAR IRF/GIRF/FEVD/stability
include("plotting/teststat_breaks.jl") # PLT-30 (#492): unit-root & break-test visuals
include("plotting/svar_setid.jl")      # PLT-31 (#493): sign/zero set-identified SVAR IRFs
include("plotting/svar_statid.jl")     # PLT-32 (#494): non-Gaussian/heteroskedastic SVAR
include("plotting/dsge_extra.jl")      # PLT-33 (#495): PF path / smoother / DSGE-GMM / Bayes sim
include("plotting/ha_dynamics.jl")     # PLT-34 (#496): distribution/inequality IRF, KS PLM, Den Haan
include("plotting/ct_olg.jl")          # PLT-35 (#497): CT Aiyagari / two-asset / Blanchard OLG
include("plotting/dcegm.jl")           # G-22 (#656): DCEGMSolution policy / threshold
include("plotting/micro_coef.jl")      # PLT-36 (#498): panel/LDV coef & marginal-effect plots
include("plotting/gmm.jl")             # PLT-37 (#499): GMM/SMM moment fit + news-impact
include("plotting/fceval.jl")          # PLT-38 (#500): forecast-eval + LP extras
include("plotting/counterfactual.jl")  # CF-22 (#402): policy-counterfactual result plots

# =============================================================================
# Exports - Types
# =============================================================================

# Input-Output analysis
export IOData, IOExtension, IOMetaData
export technical_coefficients, leontief_inverse, allocation_coefficients, ghosh_inverse
export leontief, ghosh, multipliers, IOMultipliers, linkages, LinkageResult, key_sectors
export sda, SDAResult, hypothetical_extraction
export ras, gras, balance, RASResult
export price_model, PriceModelResult
export impact, ImpactResult
export network_stats, NetworkStatsResult
export ExtractionResult

export add_extension!, intensities, emission_multipliers, footprint, FootprintResult
export aggregate, region_block, region_indices, bilateral_trade, gross_exports
export vertical_specialization, VerticalSpecialization
export export_decomposition, ExportDecomposition
export RegionalFootprintResult
export domar_weights, baqaee_farhi
export ProductionNetwork, production_network
export BFEquilibrium, bf_equilibrium
export BFLocal, BFElasticities, BFShockCurve, BFWedgeDecomp
export bf_elasticities, bf_quadratic, bf_shock_curve
export bf_wedge_decomp, cost_based_domar, revenue_based_domar
export BFMisallocation, bf_misallocation, bf_wedge_quadratic
export list_io_sources, download_io, download_oecd, download_wiod
export download_exiobase3, download_eora26, download_gloria, parse_io
export parse_icio, parse_wiod
export io_file_digest

# Abstract types
export AbstractAnalysisResult, AbstractFrequentistResult, AbstractBayesianResult
export AbstractVARModel, AbstractImpulseResponse, AbstractFEVD, AbstractPrior
export AbstractForecastResult
export point_forecast, lower_bound, upper_bound, forecast_horizon

# VAR types
export VARModel, VARForecast
export ConditionalForecast, ForecastCondition, forecast_condition, conditional_forecast

# IRF types
export ImpulseResponse, BayesianImpulseResponse

# FEVD types
export FEVD, BayesianFEVD, LPFEVD

# Prior types
export MinnesotaHyperparameters

# Factor model types
export AbstractFactorModel, FactorModel, DynamicFactorModel, GeneralizedDynamicFactorModel, FactorForecast

# Nowcasting types
export AbstractNowcastModel
export NowcastDFM, NowcastBVAR, NowcastBridge, NowcastResult, NowcastNews, NowcastForecast

# Nowcasting estimation
export nowcast_dfm, nowcast_bvar, nowcast_bridge

# News decomposition
export nowcast_news

# Nowcast/forecast dispatch
export nowcast

# Panel balancing
export balance_panel

# =============================================================================
# Exports - DSGE Models
# =============================================================================

# Abstract type
export AbstractDSGEModel
export AbstractStructuralModel, AbstractStructuralSolution, AbstractTransition

# Pillar 1 Information Structures (DSL-01, #997)
export AbstractInformationStructure, AbstractInformationCost, ShannonEntropy
export FullInformation, Shannon, StickyInformation, CognitiveDiscounting, NoisyChannel
export information_capacity_nats, information_cost_per_nat, information_noise

# Pillar 8 Structural DSL Protocols, Multi-Level IR & Kernels (DSL-01, #997)
export AbstractBlock, AbstractAgentBlock, AbstractStochasticProcess
export AbstractGrid, AbstractSolver, AbstractEstimator, AbstractIRPass
export AbstractBlockCapability
export HasFlatResiduals, HasFakeNewsSSJ, HasMitSSJ, HasMITTransition, HasPerturbation
export HasGlobalVFI, HasReiter, HasWinberry, HasInformationFriction, HasRationalInattention
export has_capability
export block_name, block_ports, block_parameters, block_capabilities
export block_steady_state, block_transition, validate_block_dag
export ExpectationNode, SymExpr
export sym_const, sym_var, sym_shock, sym_param, sym_ident, sym_ref, sym_call, sym_expect
export parse_symexpr, to_expr
export ParameterDecl, VariableDecl, ShockDecl, InformationDecl
export EquationIR, ConstraintIR, CalibrationTargetIR, OptimizeIR, AgentStateDecl
export BlockIR, AgentBlockIR, EconomyIR
export EquationBlock, AgentBlock, Economy
export AbstractResidualKernel, TapeOp, TapeKernel, PackedKernel
export ParameterPartition, StructuralSparsity, CompiledEconomy
export ScopePortCheckPass, ExpectationLiftPass, LogScaleTransformPass
export CanonicalLagLeadPass, DependencyAndSparsityPass
export default_passes, compile, residual, residual!
export kernel_jacobians, kernel_hessian
export economy_steady_state, economy_ssj_jacobian
# Pillar 8 Structural DSL Macros, Symbolic FOCs & Unified Solvers (DSL-02, #998)
export @block, @model, sym_diff, OptimizeFOCPass
export EconomySteadyState, steady_state, steady_state_sensitivity
export shock_covariance, transition, extract_lqg_ri
# Pillar 8 Unified @agent Grammar, Pre-GE Information, Typed Solvers & Presets (DSL-03, #999)
export @agent, apply_information, with_information, block_information
export InformationDecoratedBlock, AgentInformationBlock
export RouwenhorstProcess, Rouwenhorst, TauchenProcess, Tauchen
export PoissonJump, DiscreteMarkov, UniformProcess, discretize_process
export DoubleExpGrid, GeometricGrid, UniformGrid, PowerGrid, build_grid
export DiscreteHAAgentBlock, ContinuousTimeAgentBlock, LifeCycleAgentBlock
export DCEGMAgentBlock, LumpyFirmAgentBlock, IntermediaryAgentBlock
export EGM, TwoAssetEGM, DCEGM, HowardVFI, UpwindHJB, LifeCycleEGM
export SSJ, Reiter, KrusellSmith, Perturbation, Projection, PFI, VFI, RationalInattention
export MultiBlockSteadyState, SSJEconomySolution, EconomyTransition
export Presets
# Pillar 8 Orthogonal Empirical Layer: @priors, @observe & EstimationProblem (DSL-04, #1000)
export NormalMS, BetaMS, GammaMS, InvGamma1MS, InvGamma2MS, UniformMS
export JointPrior, PriorSpec, @priors, logprior, sample_prior, prior_mean, to_dsge_prior
export ObsEquationIR, ObservationModel, @observe, bind_data, compile_observation, observation_param_defaults
export EstimationProblem, PartitionedLikelihood
export MLE, SMC, SMC2, RWMH, DSGEVAR, IRFMatching, SMM, AnalyticalGMM
export estimate, estimate_mode, identify, check_invertibility, invertibility, smooth, smoother
export to_state_space_model, to_dsge_state_space

# Types
export ModelSpec, NamedEquation, NoAgents, AbstractAgentSystem, ModelIR, HouseholdSystem
export DCEGMSystem, LifeCycleSystem, ContinuousHouseholdSystem, FirmSystem, IntermediarySystem
export IntermediarySteadyState, IntermediaryPE, IntermediaryTransition
export intermediary_pe, intermediary_steady_state, intermediary_mit
export to_spec, has_kind, agents_of
export KhanThomasSteadyState, KhanThomasTransition
export khan_thomas_example, khan_thomas_steady_state, khan_thomas_mit
export LinearDSGE, DSGESolution, PerturbationSolution, ProjectionSolution, PerfectForesightPath, DSGEEstimation
export DeterminacyMap, PrunedStateSpace

# Bayesian DSGE
export BayesianDSGE, BayesianDSGESimulation
export estimate_dsge_bayes, posterior_summary, marginal_likelihood, bayes_factor
export prior_posterior_table, posterior_predictive
export posterior_mode, PosteriorMode
export mcmc_diagnostics, MCMCDiagnostics, trace
export bridge_sampling_ml
export identification_diagnostics, IdentificationDiagnostics
export learning_rate_check, LearningRateCheck
export prior_posterior_overlap, PriorPosteriorOverlap
export prior_predictive, PriorPredictiveResult
export posterior_predictive_check, PosteriorPredictiveCheck
export dynare_prior, InverseGamma1
export PrefilterSpec, apply_prefilter, invert_prefilter
export ObservationTrends, observation_trends, detect_trend

# Macro
export @dsge

# Functions
export compute_steady_state, linearize, solve, gensys, blanchard_kahn, klein, perturbation_solver
export collocation_solver, pfi_solver, perfect_foresight
export simulate, estimate_dsge
export solve_lyapunov, analytical_moments
export determinacy_region, determinacy_boundary, determinacy_label, DETERMINACY_CODES
export pruned_state_space
export evaluate_policy, evaluate_value, physical_nodes, max_euler_error, vfi_solver

# Accessors & ABCD representation
export ABCDSystem, abcd_representation
export InvertibilityResult, poor_mans_invertibility, is_invertible
export InnovationsRepresentation, innovations_representation, to_abcd
export ShockRecoverabilityResult, DSGEVARIRFAudit, shock_recoverability, population_var, compare_dsge_svar_irf
export ObservableSearchResult, search_invertible_observables
export nstates, nobservables
export nshocks, is_determined, is_stable

# OccBin types and functions
export OccBinConstraint, OccBinRegime, OccBinSolution, OccBinIRF
export parse_constraint, occbin_solve, occbin_irf

# Constraint types and helpers
export DSGEConstraint, VariableBound, NonlinearConstraint
export variable_bound, nonlinear_constraint

# DSGE Smoother and HD
export KalmanSmootherResult
export dsge_smoother, dsge_particle_smoother

# Heterogeneous Agent DSGE types
export HAGrid, IncomeProcess, IndividualProblem
export CRRAUtility, CRRAMarginalUtility, CRRAInverseMarginalUtility
export HASteadyState, HADSGESolution, KrusellSmithSolution, DenHaanAccuracy
export HAGridDiagnostics, ha_grid_diagnostics
export adaptive_asset_grid, adapt_ha_grid
export LaborSupply, labor_supply, labor_policy
export rouwenhorst, tauchen
export load_ha_example
export distribution_irf, inequality_irf, simulate_panel, den_haan_test
# Sequence-space block composition (DAG) + second-order SSJ
export AbstractSSJBlock, SimpleBlock, HetBlock, SSJModel
export SSJGEJacobian, SSJImpulseResponse
export combine_blocks, block_jacobian, ssj_jacobian, ssj_irf, ssj_arg_order
# DCEGM — discrete-continuous choice (Iskhakov et al. 2017)
export DCEGMProblem, DCEGMSolution, DCEGMDistribution
export DCEGMUtility, DCEGMIncome
export dcegm_solve, dcegm_policy, dcegm_choice_probabilities, dcegm_threshold
export dcegm_simulate, dcegm_retirement_model
export DCEGMFirm, DCEGMEquilibrium, DCEGMTransition
export dcegm_steady_state, dcegm_capital_demand, dcegm_firm_wage, dcegm_mit
# Winberry (2018) parametric distribution dynamics
export ParametricDensity, WinberryFamily
export fit_parametric_density, parametric_density, parametric_moments
export fit_winberry, winberry_moments, winberry_histogram, winberry_quadrature

# Overlapping generations (Blanchard 1985 perpetual youth)
export BlanchardOLG, BlanchardOLGSteadyState, BlanchardOLGSolution
export blanchard_steady_state, blanchard_solve, blanchard_transition
# True life-cycle OLG (Auerbach-Kotlikoff / Imrohoroglu et al.)
export LifeCycleOLG, LifeCycleSteadyState
export lifecycle_steady_state, lifecycle_policies, lifecycle_distribution
export lifecycle_income, lifecycle_survival
export LifeCycleTransition, lifecycle_transition

# Continuous-time heterogeneous agents (Achdou et al. 2022)
export CTAiyagari, CTPoissonIncome, CTSteadyState, CTTransition
export ct_hjb, ct_kfe, ct_steady_state, ct_mit_shock
export CTTwoAsset, CTTwoAssetSolution, ct_two_asset_solve
export CTTwoAssetGE, CTTwoAssetTransition, ct_two_asset_ge, ct_two_asset_mit
export hand_to_mouth, ceiling_mass, ct_two_asset_stationarity

# Counterfactual module (CF-01, #381)
export PolicyCausalEffects, PolicyRule, PolicyLoss, is_square
# Rule templates + loss builders (CF-02, #382)
export rate_peg_rule, rate_target_rule, inflation_target_rule, output_gap_rule
export ngdp_rule, taylor_rule, custom_rule
export weight_matrix, policy_loss, ait_loss, smoothing_penalty
# Empirical causal-effect adapters (CF-04, #384)
export BaselinePath, WoldRepresentation
export policy_causal_effects, baseline_path, wold_representation
# Forecast adapters (CF-05, #385)
export PolicyForecast, policy_forecast, interp_to_quarterly
# IRF-matching targets + CTW covariance (CF-06, #386)
export stacked_irf_target, ctw_covariance
# Model-implied news menus (CF-07, #387)
export policy_news_matrix
# HA sequence-space policy effects (CF-08, #388)
export sequence_jacobian
# Behavioral-expectations operators (CF-09, #389)
export cognitive_discounting, sticky_expectations, behavioral
# McKay-Wolf rule counterfactuals (CF-10, #390)
export PolicyCounterfactual, policy_counterfactual
# Optimal-policy projection (CF-11, #391)
export optimal_policy, optimal_rule
# Second-moment (Wold) counterfactuals (CF-12, #392)
export CounterfactualMoments, counterfactual_moments
# Barnichon-Mesters OPP (CF-13, #393; inference CF-14, #394)
export OPPResult, opp, estimate_opp
# Constrained OPP (CF-15, #395)
export OPPConstraint, PathFloorConstraint, FunctionConstraint
export constrained_opp, zlb_constraint
# OPP sequences + time consistency (CF-16, #396)
export OPPSequence, opp_sequence, opp_sensitivity, robust_weights
# CMW model bank (CF-17, #397)
export ModelBankMember, irf_match, posterior_model_probs, model_average
# Historical/conditional counterfactuals (CF-18, #398)
export CounterfactualHistory, counterfactual_forecast, counterfactual_history
# Spanning + forecast-sufficiency diagnostics (CF-19, #399)
export SpanningDiagnostic, ForecastSufficiency
export spanning_diagnostic, forecast_sufficiency

# Rational Inattention (Pillar 8 LQG, Dynamic, Multi-Block & Diagnostics; DSL-07, #1031)
export RationalInattentionProblem, SimsKalmanSolution, solve_ri_kalman
export DynamicRISolution, solve_ri_transition
export MultiBlockRIProblem, MultiBlockRISolution, MWAttentionResult, solve_mw_attention
export to_statespace, to_state_space
export RIEstimationResult, CGTestResult, estimate_ri, test_coibion_gorodnichenko, implied_cg_slope
export rational_inattention_jacobian, apply_behavioral
export information_capacity_bits, information_cost_per_bit

# Local Projection types
export AbstractLPModel, AbstractLPImpulseResponse, AbstractCovarianceEstimator
export LPModel, LPImpulseResponse, LPIVModel, SmoothLPModel, StateLPModel, PropensityLPModel
export StructuralLP, LPForecast
export NeweyWestEstimator, WhiteEstimator, DriscollKraayEstimator
export BSplineBasis, StateTransition, PropensityScoreConfig

# GMM types
export AbstractGMMModel, GMMModel, GMMWeighting

# =============================================================================
# Exports - Unit Root Tests
# =============================================================================

# Abstract type
export AbstractUnitRootTest

# Result types
export ADFResult, KPSSResult, PPResult, ZAResult, NgPerronResult
export JohansenResult, VARStationarityResult
export AndrewsResult, BaiPerronResult
export PANICResult, PesaranCIPSResult, MoonPerronResult
export FactorBreakResult
export FourierADFResult, FourierKPSSResult, DFGLSResult
export LMUnitRootResult, ADF2BreakResult, GregoryHansenResult

# Univariate unit root tests
export adf_test, kpss_test, pp_test, za_test, ngperron_test

# Multivariate cointegration test
export johansen_test

# Structural break tests
export andrews_test, bai_perron_test

# Panel unit root tests
export panic_test, pesaran_cips_test, moon_perron_test, panel_unit_root_summary, PanelUnitRootSummary

# First-generation panel unit root tests (EV-20, #428)
export llc_test, ips_test, breitung_panel_test, fisher_panel_test, hadri_test
export LLCResult, IPSResult, BreitungPanelResult, FisherPanelResult, HadriResult

# Panel cointegration tests (EV-21, #429)
export pedroni_test, kao_test, westerlund_test, fisher_johansen_test
export PedroniResult, KaoResult, WesterlundResult, FisherJohansenResult
# Dumitrescu-Hurlin panel Granger non-causality test (EV-24, #432)
export dh_causality_test, DumitrescuHurlinResult
# EDF goodness-of-fit battery (EV-26, #434): KS/Lilliefors/CvM/AD/Watson
export edf_test, EDFTestResult
# Equality-of-distribution + rank-correlation "Basic statistics" battery (EV-34, #442)
export equality_test, cor_test, ttest, anova_test, EqualityTestResult, CorTestResult

# Factor model structural break tests
export factor_break_test

# Extended unit root tests
export fourier_adf_test, fourier_kpss_test, dfgls_test
export lm_unitroot_test, adf_2break_test, gregory_hansen_test
export sadf_test, gsadf_test, BubbleResult   # EV-30 (#438): explosive/bubble detection
# Seasonal unit roots (HEGY) + ERS point-optimal test (EV-29, #437)
export hegy_test, ers_test, HEGYResult, ERSResult

# Residual-based / parameter-stability cointegration tests (EV-11, #419)
export engle_granger_test, phillips_ouliaris_test, hansen_instability_test, park_added_test
export EngleGrangerResult, PhillipsOuliarisResult, HansenInstabilityResult, ParkAddedResult

# Variance-ratio / random-walk tests (EV-27, #435)
export variance_ratio_test, VarianceRatioResult

# Convenience functions
export unit_root_summary, test_all_variables

# Model comparison tests
export LRTestResult, LMTestResult
export lr_test, lm_test

# Granger causality tests
export GrangerCausalityResult
export granger_test, granger_test_all

# VECM types
export VECMModel, VECMForecast, VECMGrangerResult
export VECMRestrictionTest   # EV-38 (#446)

# =============================================================================
# Exports - VAR Estimation
# =============================================================================

export estimate_var
export select_lag_order

# =============================================================================
# Exports - VECM Estimation
# =============================================================================

export estimate_vecm, to_var, select_vecm_rank
export cointegrating_rank, granger_causality_vecm
export identify_svec, SVECResult, permanent_transitory
# EV-38 (#446): Johansen LR restriction tests on the cointegrating structure
export test_beta_restriction, test_alpha_restriction, test_weak_exogeneity
export test_known_beta, test_joint_restriction

# =============================================================================
# Exports - Bayesian Estimation
# =============================================================================

export BVARPosterior, BVARForecast
export TVPVARPosterior, estimate_tvpvar, volatility_path
export MFVARPosterior, estimate_mfvar, latent_path
export optimize_hyperparameters_glp, GLPHyperparameters
export estimate_bvar
export posterior_mean_model
export posterior_median_model
export DSGEVARPrior, DSGEVARLambdaProfile, DSGEVARPosterior, dsge_var_prior, dsge_var_logml, select_dsge_var_lambda, estimate_dsge_var

# =============================================================================
# Exports - Prior Functions
# =============================================================================

export gen_dummy_obs
export log_marginal_likelihood
export optimize_hyperparameters
export optimize_hyperparameters_full

# =============================================================================
# Exports - Structural Identification
# =============================================================================

export identify_cholesky, cholesky_factor
export identify_sign
export identify_narrative
export identify_long_run
export identify_proxy, ProxySVARResult, proxy_ar_band
export estimate_svar, SVARPattern, SVARModel, recursive_pattern
export identify_max_share, MaxShareResult
export a_model_pattern, b_model_pattern, ab_model_pattern, blanchard_quah_pattern
export compute_Q, generate_Q
export compute_irf, compute_structural_shocks
export IdentificationMethod, register_identification!

# Arias et al. (2018) SVAR identification
export AbstractSVARRestriction, is_linear_zero, sign_check
export ZeroRestriction, SignRestriction, SVARRestrictions, AriasSVARResult
export check_identification, IdentificationStatus
export LongRunZeroRestriction, A0ZeroRestriction, AplusZeroRestriction
export A0SignRestriction, AplusSignRestriction
export ElasticityBound, MagnitudeBound, FEVDShareRestriction, CumulativeRestriction
export NarrativeShockRestriction, NarrativeContributionRestriction
export BayesianSetIdentifiedSVAR
export identify_arias, identify_arias_bayesian
export RobustBayesResult, identified_set_bounds, identify_robust_bayes
export zero_restriction, sign_restriction, add_zero!
export a0_zero_restriction, a0_sign_restriction
export aplus_zero_restriction, aplus_sign_restriction
export elasticity_bound, magnitude_bound, fevd_share_restriction, cumulative_restriction
export narrative_shock_restriction, narrative_contribution_restriction
export irf_percentiles, irf_mean

# Sign restriction identified set (Baumeister & Hamilton 2015)
export SignIdentifiedSet, irf_bounds, irf_median
export median_target, modal_model, joint_band, sup_t_band
export structural_shocks, label_shocks

# Mountford & Uhlig (2009) penalty function identification
export UhligSVARResult, identify_uhlig

# =============================================================================
# Exports - IRF and FEVD
# =============================================================================

export irf
export fevd
export generalized_fevd
export lp_fevd

# =============================================================================
# Exports - Historical Decomposition
# =============================================================================

export AbstractHistoricalDecomposition
export HistoricalDecomposition, BayesianHistoricalDecomposition
export historical_decomposition
export contribution, total_shock_contribution, verify_decomposition

# =============================================================================
# Exports - Report, Tables, and Result Interface
# =============================================================================

export report, refs
export table, print_table
export long_table, write_csv                 # Tables.jl-compatible tidy exports (#346)
export coef_table                            # Configurable CI coefficient table (#936)
export DEFAULT_CI_MACRO, DEFAULT_CI_MICRO, DEFAULT_QUANTILES_MACRO, DEFAULT_QUANTILES_MICRO, default_ci_level
export ReproManifest, capture_manifest, reproduce, ReproReport   # reproducibility manifest (#345)
export save_model, load_model, model_info, SERIALIZATION_FORMAT_VERSION  # versioned serialization (#347, #785)
export point_estimate, has_uncertainty, uncertainty_bounds
export set_display_backend, get_display_backend, with_display_backend
export default_abstol, default_reltol
export MacroModelError, ConvergenceError, IdentificationError, SingularSystemError, SerializationError
export SpecificationError, DataValidationError, DSGESolveError, StochasticSingularityError

# =============================================================================
# Exports - Factor Models
# =============================================================================

export estimate_factors
export ic_criteria
export scree_plot_data

# Dynamic Factor Model functions
export estimate_dynamic_factors
export ic_criteria_dynamic
export forecast
export companion_matrix_factors
export is_stationary

# Generalized Dynamic Factor Model functions
export estimate_gdfm
export GDFMNowcastResult, nowcast_gdfm
export FHLZModel, estimate_gdfm_fhlz
export CointegratedGDFM, estimate_gdfm_i1
export BandPassGDFMResult, EurocoinResult, SpectralFEVDResult
export bandpass_gdfm, eurocoin_indicator, spectral_fevd
export ic_criteria_gdfm
export hallin_liska, HallinLiskaResult
export bai_ng_q, BaiNgQResult
export amengual_watson_q, AmengualWatsonResult
export OnatskiQTestResult, AhnHorensteinResult, OnatskiEDResult
export onatski_q_test, onatski_q_select, ahn_horenstein, onatski_ed
export common_variance_share
export spectral_eigenvalue_plot_data
export TimeVaryingGDFM, estimate_tv_gdfm

# Structural DFM types and estimation
export StructuralDFM, estimate_structural_dfm, varindex, structural_shocks

# FAVAR types and estimation
export FAVARModel, BayesianFAVAR
export estimate_favar
export favar_panel_irf, favar_panel_forecast, sdfm_panel_irf
export QuantileVARModel, QuantileImpulseResponse, QuantileFAVAR, VBQuantileFAVAR
export estimate_qvar, qirf, estimate_qfavar, qfavar_panel_irf, qfavar_panel_forecast

# Quantile Factor Model types and estimation
export QuantileFactorModel, QFMICResult, estimate_qfm, ic_criteria_qfm
export QuantileFactorGrid, QFMSpanningResult, QFMLoadingConstancyTest
export test_qfm_spanning, test_qfm_loading_constancy
export QuantileFactorPanelModel, estimate_xtqreg_factors

# =============================================================================
# Exports - Utility Functions
# =============================================================================

export set_log_level, with_min_level          # structured-logging facade (#348)
export robust_inv
export safe_cholesky
export safe_cholesky_jitter
export construct_var_matrices
export extract_ar_coefficients
export companion_matrix

# Type accessor functions
export nvars, nlags, ncoefs, effective_nobs

# =============================================================================
# Exports - Local Projections
# =============================================================================

# Core LP estimation (Jordà 2005)
export estimate_lp, lp_irf, cumulative_irf
export estimate_lp_multi, estimate_lp_cholesky, compare_var_lp
export structural_lp

# HAC covariance estimators
export newey_west, white_vcov, driscoll_kraay, optimal_bandwidth_nw
export robust_vcov, long_run_variance, long_run_covariance
export register_cov_estimator!

# Long-run variance toolkit (EV-12)
export lrvar, lrcov, lrcov_oneside, varhac, optimal_bandwidth_nw94

# Single-equation cointegrating regression (EV-10, #418): FMOLS/CCR/DOLS
export estimate_cointreg, CointRegModel
export estimate_xtcointreg, PanelCointRegModel   # EV-22 (#430): panel FMOLS/DOLS

# LP-IV (Stock & Watson 2018)
export estimate_lp_iv, lp_iv_irf
export montiel_olea_pflueger_f, lp_iv_ar_band, MontielOleaPfluegerF, LPIVARBand
export weak_instrument_test, sargan_test

# Smooth LP (Barnichon & Brownlees 2019)
export estimate_smooth_lp, smooth_lp_irf
export bspline_basis, cross_validate_lambda, compare_smooth_lp

# State-dependent LP (Auerbach & Gorodnichenko 2013)
export estimate_state_lp, state_irf
export logistic_transition, exponential_transition, indicator_transition
export estimate_transition_params, test_regime_difference

# Propensity score LP (Angrist et al. 2018)
export estimate_propensity_lp, propensity_irf
export estimate_propensity_score, inverse_propensity_weights
export doubly_robust_lp, propensity_diagnostics

# =============================================================================
# Exports - GMM Estimation
# =============================================================================

export estimate_gmm, gmm_objective, gmm_summary
export optimal_weighting_matrix, identity_weighting
export j_test, numerical_gradient
export estimate_lp_gmm, lp_gmm_moments
export linear_gmm_solve, gmm_sandwich_vcov, andrews_lu_mmsc
export ParameterTransform, to_unconstrained, to_constrained, transform_jacobian, log_jacobian
export SMMModel, estimate_smm, autocovariance_moments, autocovariance_moment_contributions

# =============================================================================
# Exports - Panel VAR
# =============================================================================

# Types
export PVARModel, PVARStability, PVARTestResult

# Estimation
export estimate_pvar, estimate_pvar_feols

# Analysis
export pvar_oirf, pvar_girf, pvar_fevd, pvar_stability
# Name-carrying wrappers for plotting (PLT-29)
export pvar_irf, pvar_fevd_result

# Bootstrap
export pvar_bootstrap_irf

# Specification tests
export pvar_hansen_j, pvar_mmsc, pvar_lag_selection, arellano_bond_ar_test

# =============================================================================
# Exports - Panel Regression
# =============================================================================

# Types
export PanelRegModel, PanelIVModel, PanelLogitModel, PanelProbitModel, PanelTestResult

# Estimation
export estimate_xtreg, estimate_xtiv, estimate_xtlogit, estimate_xtprobit
export absorb_fe

# Specification tests
export hausman_test, breusch_pagan_test, f_test_fe
export pesaran_cd_test, wooldridge_ar_test, modified_wald_test

# =============================================================================
# Exports - Difference-in-Differences / Event Study
# =============================================================================

# Types
export DIDResult, EventStudyLP, LPDiDResult, BaconDecomposition
export PretrendTestResult, NegativeWeightResult, HonestDiDResult

# Estimation
export estimate_did, estimate_event_study_lp, estimate_lp_did

# Sensitivity analysis
export honest_did

# Diagnostics
export bacon_decomposition, pretrend_test, negative_weight_check

# =============================================================================
# Exports - ARIMA Models
# =============================================================================

# Abstract type
export AbstractARIMAModel

# Model types
export ARModel, MAModel, ARMAModel, ARIMAModel, SARIMAModel
export ARIMAForecast, ARIMAOrderSelection

# Type accessors
export ar_order, ma_order, diff_order

# Estimation functions
export estimate_ar, estimate_ma, estimate_arma, estimate_arima
export estimate_sarima, auto_sarima

# Order selection
export select_arima_order, auto_arima, ic_table

# ARFIMA — fractional integration (EV-13, #421)
export estimate_arfima, ARFIMAModel
export gph_test, local_whittle, GPHResult, LocalWhittleResult

# State-space module (EV-37, #445): public Kalman MLE + TVP regression
export StateSpaceModel, SteadyStateKalman, steady_state_kalman
export estimate_statespace, estimate_tvp_reg, local_level, local_linear_trend

# =============================================================================
# Exports - Non-Gaussian VAR Identification
# =============================================================================

# Abstract types
export AbstractNormalityTest, AbstractNonGaussianSVAR

# Result types
export NormalityTestResult, NormalityTestSuite
export ICASVARResult, NonGaussianMLResult, NonGaussianGMMResult
export LewisTVVResult
export SVSVARResult
export MarkovSwitchingSVARResult, GARCHSVARResult
export SmoothTransitionSVARResult, ExternalVolatilitySVARResult
export IdentifiabilityTestResult

# Normality tests
export jarque_bera_test, mardia_test, doornik_hansen_test
export henze_zirkler_test, normality_test_suite

# ICA-based SVAR identification
export identify_fastica, identify_jade, identify_sobi
export identify_dcov, identify_hsic, identify_cvm

# Non-Gaussian ML SVAR
export identify_student_t, identify_mixture_normal
export identify_pml, identify_skew_normal, identify_nongaussian_ml
export LMSSVARResult, estimate_lms_svar, lms_project_B
export SVARHypothesisTest, NonGaussianDiagnostics
export recursiveness_hypothesis, impact_zero_hypothesis, impact_linear_hypothesis
export long_run_hypothesis, horizon_irf_hypothesis, mixed_svar_hypothesis
export nonlinear_svar_hypothesis, test_svar_hypothesis, diagnose_nongaussian_svar

# Moment-based GMM SVAR
export identify_gmm_moments
export LanneLuotoGMMResult, GMMMomentSelectionResult,
       estimate_lanne_luoto_gmm, select_gmm_moments

# Time-varying-volatility SVAR (Lewis 2021)
export identify_lewis_tvv

# Stochastic-volatility SVAR, EM-ML (Bertsche–Braun 2022)
export identify_sv_svar

# Heteroskedasticity identification
export identify_markov_switching, identify_garch
export identify_smooth_transition, identify_external_volatility

# Identifiability tests
export test_shock_gaussianity
export test_gaussian_vs_nongaussian, test_shock_independence
export test_overidentification, test_label_stability
export test_lambda_distinct, test_restrictions
export test_gaussian_shock_count

# Non-fundamental Strong SVARMA core & estimation (NGID-05 #905, NGID-06 #906, NGID-07 #907)
export SVARMAModel, ssvarma_filter_shocks, fundamentalness_regime, blaschke_representations
export estimate_ssvarma
export FundamentalnessTestResult, SufficientInformationTestResult
export test_fundamentalness, test_sufficient_information

# =============================================================================
# Exports - Volatility Models (ARCH/GARCH/SV)
# =============================================================================

# Abstract type
export AbstractVolatilityModel

# ARCH types and estimation
export ARCHModel, VolatilityForecast
export estimate_arch
export arch_lm_test, ljung_box_squared

# GARCH types and estimation
export GARCHModel, EGARCHModel, GJRGARCHModel
export estimate_garch, estimate_egarch, estimate_gjr_garch
export estimate_garch_midas, GarchMidasModel   # EV-02 (#410): GARCH-MIDAS
export estimate_figarch, estimate_fiegarch, FIGARCHModel, FIEGARCHModel   # EV-14 (#422): FIGARCH/FIEGARCH
export news_impact_curve
# EV-15 (#423): IGARCH / Component-GARCH / APARCH + volatility misspecification tests
export IGARCHModel, CGARCHModel, APARCHModel
export estimate_igarch, estimate_cgarch, estimate_aparch
export component_variances, sign_bias_test, nyblom_test

# Multivariate GARCH (EV-16, #424): CCC / DCC / BEKK
export AbstractMGARCHModel, MGARCHModel
export estimate_ccc, estimate_dcc, estimate_bekk
export covariances, correlations, variances

# SV types and estimation
export SVModel
export estimate_sv

# Type accessors
export arch_order, garch_order, persistence, halflife, unconditional_variance

# =============================================================================
# Exports — Nonlinear Time Series (threshold/SETAR)
# =============================================================================

export AbstractNonlinearTSModel
export ThresholdModel, ThresholdForecast, HansenLinearityTest
export estimate_threshold, estimate_setar, hansen_linearity_test
# EV-06: smooth-transition autoregression (STAR/LSTR1/LSTR2/ESTR)
export STARModel, STARForecast
export estimate_star, star_linearity_test
# EV-07: Markov-switching regression / mean-switching AR (Hamilton 1989; Kim 1994)
export MSRegModel, MSForecast
export estimate_ms, estimate_ms_ar

# =============================================================================
# Exports — Nonparametric regression & density (EV-33, #441)
# =============================================================================
export KernelDensity, KernelRegression, LowessFit
export kernel_density, kernel_reg, lowess

# =============================================================================
# Exports - Spectral Analysis & ACF/PACF
# =============================================================================

# Result types
export ACFResult, SpectralDensityResult, CrossSpectrumResult, TransferFunctionResult

# ACF/PACF/CCF
export acf, pacf, acf_pacf, ccf

# Spectral estimation
export periodogram, spectral_density

# Cross-spectral analysis
export cross_spectrum, coherence, phase, gain

# Spectral diagnostics
export band_power

# Filtering
export ideal_bandpass, transfer_function

# Portmanteau & serial correlation tests
export LjungBoxResult, BoxPierceResult, DurbinWatsonResult
export FisherTestResult, BartlettWhiteNoiseResult
export ljung_box_test, box_pierce_test, durbin_watson_test
export fisher_test, bartlett_white_noise_test
# BDS independence test (EV-28, #436)
export bds_test, BDSResult

# =============================================================================
# Exports - Time Series Filters
# =============================================================================

# Abstract type
export AbstractFilterResult

# Result types
export HPFilterResult, HamiltonFilterResult, BeveridgeNelsonResult
export BaxterKingResult, BoostedHPResult, X13FilterResult

# Filter functions
export hp_filter, hamilton_filter, beveridge_nelson, baxter_king, boosted_hp
export x13_filter

# Accessors
export trend, cycle, seasonal, adjusted

# =============================================================================
# Exports - StatsAPI Interface
# =============================================================================

export fit, coef, vcov, residuals, predict, fitted
export r2, aic, bic, dof, dof_residual, nobs
export loglikelihood, confint, stderror, islinear

# =============================================================================
# Exports - Data Module
# =============================================================================

# Data types and frequency
export AbstractMacroData, TimeSeriesData, PanelData, CrossSectionData
export Frequency, Daily, Monthly, Quarterly, Yearly, Mixed, Other

# Constructors and accessors
export varnames, frequency, time_index, obs_id, rename_vars!
export set_time_index!, set_obs_id!, desc, vardesc, set_desc!, set_vardesc!, dates, set_dates!
export xtset, isbalanced, groups, ngroups, group_data, panel_summary
export panel_lag, panel_lead, panel_diff, add_panel_lag, add_panel_lead, add_panel_diff

# Validation
export DataDiagnostic, diagnose, fix, dropna, keeprows, validate_for_model

# Transformations
export apply_tcode, inverse_tcode, apply_filter

# Summary statistics
export DataSummary, describe_data

# Conversion
export to_matrix, to_vector

# Examples
export load_example

# Simulation DGPs (public simulators, ex-test/dgp)
export dgp_var, lyapunov_gamma0, var_irf, var_fevd, var_hd
export dgp_nongaussian_var, dgp_heteroskedastic_var, dgp_ssvarma
export dgp_arima, dgp_trend_cycle, dgp_ar2_peak, dgp_lagged_pair, dgp_state_space, dgp_unit_root_pair
export dgp_vecm, dgp_cointreg, dgp_panel_var, dgp_ardl, dgp_nardl, dgp_pmg
export dgp_garch_family, dgp_sv, dgp_mgarch, dgp_midas
export dgp_dynamic_factors, dgp_mixed_frequency_panel, dgp_quantile_factors, dgp_qfavar
export dgp_infinite_gdfm
export dgp_lp_iv, dgp_state_dependent_var, dgp_propensity, dgp_hac
export dgp_cross_section, dgp_panel, dgp_staggered_did
export dgp_regime_switching
export dgp_gmm, dgp_pce_draws, dgp_dsge_observed
export arma_spectrum, mm_aggregate, logit_ame, probit_ame

# =============================================================================
# Exports - Cross-Sectional Regression
# =============================================================================

# Types
export RegModel, LogitModel, ProbitModel, MarginalEffects
export OrderedLogitModel, OrderedProbitModel, estimate_ologit, estimate_oprobit
export generalized_residuals   # #507: ordered-model score residual
export MultinomialLogitModel, estimate_mlogit
export RIDiscreteChoiceSolution, RIIIADiagnostic, RILogitModel, solve_ri_discrete, test_ri_iia, estimate_ri_logit

# Estimation
export estimate_reg, estimate_iv, estimate_logit, estimate_probit
export conley_se
export estimate_qreg, QuantileRegModel
export estimate_rdd, RDDResult
export wild_cluster_bootstrap, WildClusterBootstrap
export anderson_rubin_test, anderson_rubin_ci, AndersonRubinTest, AndersonRubinCI

# Penalized regression — EV-03 (#411)
export PenalizedRegModel, estimate_ridge, estimate_lasso, estimate_elastic_net

# Variable selection — EV-04 (#412): stepwise / best-subset / GETS
export select_variables, SelectionResult

# Censored / truncated regression — EV-17 (#425)
export TobitModel, TruncRegModel, estimate_tobit, estimate_truncreg

# Heckman sample-selection model — EV-18 (#426)
export HeckmanModel, estimate_heckman

# Count-data regression — EV-19 (#427)
export PoissonModel, NegBinModel, DispersionTest,
       estimate_poisson, estimate_nbreg, dispersion_test, incidence_rate_ratio

# Robust regression (M / MM estimation) — EV-40 (#448)
export RobustRegModel, estimate_robust

# Systems estimation — SUR / 3SLS (EV-35, #443)
export estimate_sur, estimate_3sls, SURModel, ThreeSLSModel

# Marginal effects, diagnostics, prediction
export marginal_effects, odds_ratio, vif, classification_table, OddsRatio, MultinomialMarginalEffects
export brant_test, hausman_iia

# OLS residual diagnostics — EV-31 (#439)
# Note: `breusch_pagan_test` is ALSO exported for PanelRegModel (src/preg, line ~821);
# these are distinct methods on the same generic — do not deduplicate the symbol.
export white_test, breusch_pagan_test, glejser_test, harvey_test,
       breusch_godfrey_test, reset_test, RegDiagnosticResult

# Stability & influence diagnostics — EV-32 (#440)
export recursive_residuals, cusum_test, cusumsq_test, chow_test, influence_stats,
       StabilityResult, InfluenceStats

# =============================================================================
# Exports — MIDAS Regression (EV-01)
# =============================================================================

export estimate_midas, MidasModel, MidasForecast, midas_weights

# =============================================================================
# Exports — ARDL & Bounds Test (EV-08, #416)
# =============================================================================

export estimate_ardl, bounds_test, long_run, ecm_form, ARDLModel, ARDLLongRun, ARDLBoundsTest
# NARDL — nonlinear (asymmetric) ARDL (EV-09, #417)
export estimate_nardl, symmetry_test, dynamic_multipliers,
       NARDLModel, NARDLSymmetryTest, NARDLMultipliers

# =============================================================================
# Exports — Panel ARDL: PMG / MG / DFE (EV-23, #431)
# =============================================================================

export estimate_pmg, PMGModel

# =============================================================================
# Exports — Forecast Evaluation & Combination (EV-39, #447)
# =============================================================================

export forecast_evaluate, diebold_mariano, clark_west, mincer_zarnowitz,
       forecast_encompassing, combine_forecasts,
       ForecastEvaluation, DMTestResult, ClarkWestResult, MincerZarnowitzResult,
       ForecastEncompassingResult, ForecastCombination

# QFM Distributional Forecasting & Growth-at-Risk (QFM-07, #889)
export GrowthAtRiskResult, growth_at_risk

# =============================================================================
# Exports - Plotting
# =============================================================================

export plot_result, PlotOutput, save_plot, display_plot, render_svg, render_png, render_pdf

# =============================================================================
# Exports - License
# =============================================================================

export warranty, conditions

# =============================================================================
# GPL Notice and License Functions
# =============================================================================

"""
    warranty()

Display the GPL-3.0 Disclaimer of Warranty and Limitation of Liability
(Sections 15-16 of the GNU General Public License).
"""
function warranty()
    println("""
  15. Disclaimer of Warranty.

  THERE IS NO WARRANTY FOR THE PROGRAM, TO THE EXTENT PERMITTED BY
APPLICABLE LAW.  EXCEPT WHEN OTHERWISE STATED IN WRITING THE COPYRIGHT
HOLDERS AND/OR OTHER PARTIES PROVIDE THE PROGRAM "AS IS" WITHOUT WARRANTY
OF ANY KIND, EITHER EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE.  THE ENTIRE RISK AS TO THE QUALITY AND PERFORMANCE OF THE PROGRAM
IS WITH YOU.  SHOULD THE PROGRAM PROVE DEFECTIVE, YOU ASSUME THE COST OF
ALL NECESSARY SERVICING, REPAIR OR CORRECTION.

  16. Limitation of Liability.

  IN NO EVENT UNLESS REQUIRED BY APPLICABLE LAW OR AGREED TO IN WRITING
WILL ANY COPYRIGHT HOLDER, OR ANY OTHER PARTY WHO MODIFIES AND/OR CONVEYS
THE PROGRAM AS PERMITTED ABOVE, BE LIABLE TO YOU FOR DAMAGES, INCLUDING ANY
GENERAL, SPECIAL, INCIDENTAL OR CONSEQUENTIAL DAMAGES ARISING OUT OF THE
USE OR INABILITY TO USE THE PROGRAM (INCLUDING BUT NOT LIMITED TO LOSS OF
DATA OR DATA BEING RENDERED INACCURATE OR LOSSES SUSTAINED BY YOU OR THIRD
PARTIES OR A FAILURE OF THE PROGRAM TO OPERATE WITH ANY OTHER PROGRAMS),
EVEN IF SUCH HOLDER OR OTHER PARTY HAS BEEN ADVISED OF THE POSSIBILITY OF
SUCH DAMAGES.""")
    nothing
end

"""
    conditions()

Display the GPL-3.0 conditions for conveying copies and modified versions
(Sections 4-5 of the GNU General Public License).
"""
function conditions()
    println("""
  4. Conveying Verbatim Copies.

  You may convey verbatim copies of the Program's source code as you
receive it, in any medium, provided that you conspicuously and
appropriately publish on each copy an appropriate copyright notice;
keep intact all notices stating that this License and any
non-permissive terms added in accord with section 7 apply to the code;
keep intact all notices of the absence of any warranty; and give all
recipients a copy of this License along with the Program.

  You may charge any price or no price for each copy that you convey,
and you may offer support or warranty protection for a fee.

  5. Conveying Modified Source Versions.

  You may convey a work based on the Program, or the modifications to
produce it from the Program, in the form of source code under the
terms of section 4, provided that you also meet all of these conditions:

    a) The work must carry prominent notices stating that you modified
    it, and giving a relevant date.

    b) The work must carry prominent notices stating that it is
    released under this License and any conditions added under section
    7.  This requirement modifies the requirement in section 4 to
    "keep intact all notices".

    c) You must license the entire work, as a whole, under this
    License to anyone who comes into possession of a copy.  This
    License will therefore apply, along with any applicable section 7
    additional terms, to the whole of the work, and all its parts,
    regardless of how they are packaged.  This License gives no
    permission to license the work in any other way, but it does not
    invalidate such permission if you have separately received it.

    d) If the work has interactive user interfaces, each must display
    Appropriate Legal Notices; however, if the Program has interactive
    interfaces that do not display Appropriate Legal Notices, your
    work need not make them do so.

  See the full LICENSE file for the complete GNU General Public License.""")
    nothing
end

function __init__()
    if isinteractive() && get(ENV, "MACROECONOMETRICMODELS_QUIET", "") != "1"
        printstyled("MacroEconometricModels.jl"; bold=true)
        println("  Copyright (C) 2025-2026  Wookyung Chung")
        println("This program comes with ABSOLUTELY NO WARRANTY; for details type `warranty()`.")
        println("This is free software, and you are welcome to redistribute it")
        println("under certain conditions; type `conditions()` for details.")
    end
end

# PrecompileTools workload — LAST, after every entry point is defined (#253).
include("precompile.jl")

end # module

<img width="1760" height="600" alt="MacroEconometricModels.jl" src="https://raw.githubusercontent.com/FriedmanJP/MacroEconometricModels.jl/main/banner.png" />

# MacroEconometricModels.jl

[![CI](https://github.com/FriedmanJP/MacroEconometricModels.jl/actions/workflows/CI.yml/badge.svg?branch=main&event=push)](https://github.com/FriedmanJP/MacroEconometricModels.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/FriedmanJP/MacroEconometricModels.jl/graph/badge.svg)](https://codecov.io/gh/FriedmanJP/MacroEconometricModels.jl)
[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://api.friedman.jp/MacroEconometricModels.jl/stable/)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![Julia 1.13+](https://img.shields.io/badge/julia-1.13%2B-9558B2.svg)](https://julialang.org/)
[![License: GPL-3.0-only](https://img.shields.io/badge/license-GPL--3.0--only-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18439170.svg)](https://doi.org/10.5281/zenodo.18439170)

**MacroEconometricModels.jl** is a pure-Julia package for empirical and structural macroeconometrics, spanning univariate and multivariate time series, dynamic general-equilibrium modeling, cross-sectional and panel econometrics, hypothesis testing, and input-output analysis. It provides one unified workflow from data transformation, estimation, structural identification, and equilibrium solution to publication-ready tables, graphics, and reproducible archives.

### When to Use MacroEconometricModels.jl

- **Collaborating without license walls**: Share and run full empirical and structural scripts across coauthors, research assistants, and cluster nodes without hitting seat limits, campus-only licenses, or paid add-on toolboxes.
- **Demanding compiled speed and parallel execution**: Native Julia code and multi-threaded execution speed up bootstrap confidence bands, Bayesian MCMC and SMC² samplers, Monte Carlo experiments, and heterogeneous-agent solvers while producing identical random draws regardless of thread count.
- **Bridging empirical estimates and structural models**: Estimate impulse responses with SVARs or Local Projections and feed them straight into DSGE-VARs, minimum-distance structural estimation, or policy counterfactuals without passing CSV files across languages.
- **Cross-checking identification sensitivity**: Compare recursive, short- and long-run zero, sign, narrative, external-instrument, max-share, non-Gaussian, and heteroskedastic identification alongside Local Projections on the same dataset without porting separate replication codes.
- **Building journal-ready replication packages**: Generate LaTeX, HTML, and plain-text tables, static SVG and PDF figures or offline interactive plots, AEA-formatted method citations, and checksummed replication manifests directly from estimated models.
- **Teaching macroeconomics and econometrics**: Cover undergraduate and graduate textbook syllabi across both empirical econometrics and structural macroeconomics in one free install, from OLS, panel methods, and SVARs to RBC, New Keynesian DSGE, OLG, and HANK, with offline datasets and data generators included.

---

## Installation

**MacroEconometricModels.jl** `v2.2.4` requires **Julia 1.13** or newer. Install from the Julia General registry:

```julia
using Pkg
Pkg.add("MacroEconometricModels")
```

### Optional Package Extensions

All core functionality runs without installing any optional dependencies. Importing an extension package automatically activates additional backends:

| Optional Package(s) | Capability Unlocked |
| :--- | :--- |
| `NonlinearSolve` | Optional trust-region and Newton-Raphson steady-state backends alongside the built-in pure-Julia Dogleg QR solver |
| `JuMP` + `Ipopt` | Alternative interior-point NLP solver for constrained DSGE steady states (`solver=:ipopt`) alongside built-in `MadNLPCore` |
| `JuMP` + `PATHSolver` | Mixed complementarity problem (MCP) solver for complementarity-constrained equilibria (`solver=:path`) |
| `XLSX` | Excel workbook ingestion for official multi-regional input-output (MRIO) tables |
| `ZipFile` | Direct ZIP archive extraction for OECD ICIO (`parse_icio`) and generic delimited ZIP input-output tables |

See [Installation](https://api.friedman.jp/MacroEconometricModels.jl/stable/getting_started/installation/) for setup details.

---

## Documentation

- **User Manual:** [https://api.friedman.jp/MacroEconometricModels.jl/stable/](https://api.friedman.jp/MacroEconometricModels.jl/stable/)
- **First Empirical Workflow:** [Step-by-Step Walkthrough](https://api.friedman.jp/MacroEconometricModels.jl/stable/getting_started/first_workflow/)
- **Method Selection Guide:** [Choosing a Model](https://api.friedman.jp/MacroEconometricModels.jl/stable/getting_started/choosing_a_model/)
- **Upgrading from `v1.x`:** [Release v2.0.0 Migration Guide](https://api.friedman.jp/MacroEconometricModels.jl/stable/getting_started/migration_v2/) · [Structural v2.0.0 Migration Cookbook](https://api.friedman.jp/MacroEconometricModels.jl/stable/getting_started/dsge_migration_v2/)
- **API Reference and Bibliography:** [API Reference](https://api.friedman.jp/MacroEconometricModels.jl/stable/api/) · [Bibliography](https://api.friedman.jp/MacroEconometricModels.jl/stable/bibliography/)

---

## Quick Start

Click any workflow below to expand its runnable Julia script, console output, and figures:

<details>
<summary><strong>1. Empirical Macroeconometrics: Uhlig (2005) Sign-Restricted Monetary SVAR</strong></summary>

Replicate Uhlig (2005) agnostic sign-restriction identification on bundled US quarterly FRED-QD data (1965Q1–2003Q4), restricting the GDP deflator and commodity prices non-positive and the federal funds rate non-negative for two quarters while leaving real GDP unrestricted:

```julia
using MacroEconometricModels

# Load US quarterly FRED-QD (1965Q1–2003Q4) and scale log levels to 100 × log
qd  = load_example(:fred_qd)
raw = qd[25:180, ["GDPC1", "GDPCTPI", "PPICMM", "FEDFUNDS"]]
X   = copy(to_matrix(raw))
X[:, 1:3] .= 100.0 .* (log.(X[:, 1:3]) .- log.(X[1:1, 1:3]))
d   = TimeSeriesData(X; varnames=["Real GDP", "GDP Deflator", "Commodity", "Fed Funds"],
                     frequency=Quarterly)

# Bayesian VAR(4) with Uhlig (2005) agnostic sign restrictions over h = 0..2 quarters:
# GDP Deflator ≤ 0, Commodity ≤ 0, Fed Funds ≥ 0; Real GDP left unrestricted
bvar = estimate_bvar(d, 4; prior=:minnesota,
                     hyper=MinnesotaHyperparameters(; tau=0.5),
                     n_draws=300, seed=42)
rest = SVARRestrictions(4; signs=[
    sign_restriction(2, 1, :negative; horizons=0:2),
    sign_restriction(3, 1, :negative; horizons=0:2),
    sign_restriction(4, 1, :positive; horizons=0:2),
])

res_irf = irf(bvar, 20; method=:arias, restrictions=rest,
              n_rotations=80, compute_weights=false,
              shock_names=["Monetary Policy", "Unidentified 1", "Unidentified 2", "Unidentified 3"],
              seed=42)
report(res_irf)
save_plot(plot_result(res_irf; shock="Monetary Policy", ncols=2), "uhlig_monetary_irf.svg")
```

```text
    Bayesian Impulse Response Functions

  Variables                             4
  Shocks                                4
  Horizon                  20 (h = 0..19)
  Quantiles                 16%, 50%, 84%
  Effective draws   1134/1143 (9 dropped)

                          Shock: Monetary Policy (Point)

                      h=0        h=1        h=4        h=8       h=12       h=19

  Real GDP         0.2618     0.2609     0.1511     0.0283     0.0210     0.0346
  GDP Deflator   -0.0915*   -0.1330*   -0.2804*   -0.4392*   -0.5723*   -0.6874*
  Commodity      -1.3948*   -1.9695*   -2.2057*   -2.5205*   -2.1063*   -1.2102*
  Fed Funds       0.4210*    0.4056*    0.1931*    -0.0487    -0.1286    -0.1033

  ... (Unidentified 1–3 omitted)

* Credible interval excludes zero
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/plots/readme_uhlig_irf_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/plots/readme_uhlig_irf.svg">
  <img alt="Uhlig (2005) sign-restricted monetary policy shock impulse responses on US quarterly FRED-QD" src="docs/src/assets/plots/readme_uhlig_irf.svg" width="100%">
</picture>

</details>

<details>
<summary><strong>2. Structural Macroeconometrics: New Keynesian Zero Lower Bound (OccBin)</strong></summary>

Declare a three-equation New Keynesian monetary economy with an occasionally binding Zero Lower Bound (`i[t] >= 0.0 ⟂ :taylor`; Guerrieri and Iacoviello 2015), solve a contractionary natural-rate shock via piecewise-linear perturbation, and compare unconstrained linear versus ZLB-constrained impulse responses:

```julia
using MacroEconometricModels

nk_zlb = @model NKZeroLowerBound begin
    @parameters begin
        β    = 0.99
        σ    = 1.0
        κ    = 0.15
        φ_π  = 1.5
        φ_y  = 0.125
        ρ_r  = 0.80
        i_ss = 1.0
    end
    @variables y, π, i, r_n
    @shocks ε_r ~ Normal(0, 1.0)
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (1 / σ) * (i[t] - i_ss - 𝔼[π[t + 1]]) + r_n[t]
        :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
        :taylor => i[t] = i_ss + φ_π * π[t] + φ_y * y[t]
        :nat    => r_n[t] = ρ_r * r_n[t - 1] + ε_r[t]
    end
    @steady_state begin
        y   = 0.0
        π   = 0.0
        i   = i_ss
        r_n = 0.0
    end
    @constraints begin
        :zlb => (i[t] >= 0.0) ⟂ :taylor
    end
end

shocks = zeros(40, 1)
shocks[1, 1] = -1.8
ob   = occbin_solve(nk_zlb, shocks)
oirf = irf(ob, 16; shock=:ε_r, shock_size=-1.8)
report(ob)
report(oirf)
save_plot(plot_result(oirf; var=["y", "π", "i"]), "nk_zlb_occbin_irf.svg")
```

```text
OccBin Piecewise-Linear Solution

  Variables           4
  Periods            40
  Constraints         1
  Binding periods     5
  Converged         Yes
  Iterations          2

   Steady State

  y     0.000000
  π     0.000000
  i     1.000000
  r_n   0.000000

       OccBin IRF Comparison

  Shock                        ε_r
  Variables                      4
  Horizon           16 (h = 0..15)
  Binding periods                5
  Max deviation             4.7580
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/plots/readme_occbin_zlb_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/plots/readme_occbin_zlb.svg">
  <img alt="New Keynesian Zero Lower Bound OccBin linear versus piecewise-linear impulse responses" src="docs/src/assets/plots/readme_occbin_zlb.svg" width="100%">
</picture>

</details>

<details>
<summary><strong>3. Empirical–Structural Bridge: Narrative LP-IV and Minimum-Distance DSGE Estimation</strong></summary>

Identify causal US monetary policy impulse responses over 1969Q1–2007Q4 on the bundled quarterly monetary panel (`:mp_shocks`; McKay and Wolf 2023) by instrumenting the federal funds rate with Romer and Romer (2004) narrative shocks via 2SLS local projections (Stock and Watson 2018), verify instrument strength with Montiel Olea and Pflueger (2013) effective *F* and Anderson and Rubin (1949) confidence bands, and discipline a hybrid New Keynesian DSGE with external habit and inflation indexation by minimum-distance impulse-response matching (Christiano, Eichenbaum, and Evans 2005):

```julia
using MacroEconometricModels

mp   = load_example(:mp_shocks)
win  = 37:192                              # 1969Q1–2007Q4 (156 US quarters)
Y_us = mp.data[win, 1:4]
Z_rr = reshape(mp.data[win, 5], :, 1)      # Romer–Romer narrative monetary shock

# 1. Empirical step: 2SLS Local Projections (LP-IV) + weak-IV diagnostics
lp_iv = estimate_lp_iv(Y_us, 3, Z_rr, 12; lags=2, response_vars=[1, 2, 3],
                       varnames=["Output Gap", "Inflation", "Fed Funds", "Commodity Prices"])
mop   = montiel_olea_pflueger_f(lp_iv; tau=0.10)
ar_b  = lp_iv_ar_band(lp_iv; conf_level=0.68, n_grid=121, responses=[1, 2])
report(lp_iv)
report(mop)
save_plot(plot_result(ar_b), "us_lp_iv_ar_bands.svg")

# 2. Structural step: Hybrid New Keynesian DSGE estimated by IRF matching against LP-IV
hybrid_nk = @model HybridNK begin
    @parameters begin
        β   = 0.99
        σ   = 1.0
        h   = 0.75
        γ_p = 0.65
        κ   = 0.04
        φ_π = 1.50
        φ_y = 0.15
        ρ_i = 0.82
        ρ_m = 0.25
        σ_m = 0.25
    end
    @variables y, π, i, m
    @shocks ε_m ~ Normal(0, σ_m)
    @equations begin
        :is     => y[t] = (1 / (1 + h)) * 𝔼[y[t + 1]] + (h / (1 + h)) * y[t - 1] -
                          ((1 - h) / (σ * (1 + h))) * (i[t - 1] - 𝔼[π[t]])
        :nkpc   => π[t] = (β / (1 + β * γ_p)) * 𝔼[π[t + 1]] +
                          (γ_p / (1 + β * γ_p)) * π[t - 1] + (κ / (1 + β * γ_p)) * y[t]
        :taylor => i[t] = ρ_i * i[t - 1] + (1 - ρ_i) * (φ_π * π[t] + φ_y * y[t]) + m[t]
        :mon    => m[t] = ρ_m * m[t - 1] + ε_m[t]
    end
    @steady_state begin
        y = 0.0
        π = 0.0
        i = 0.0
        m = 0.0
    end
end

obs_us = @observe USMonetaryObs begin
    ygap[t] ~ y[t]
    infl[t] ~ 4.0 * π[t]
    ffr[t]  ~ 4.0 * i[t]
end

bounds_pr = @priors begin
    h   ~ BetaMS(0.75, 0.10)
    γ_p ~ BetaMS(0.65, 0.15)
    κ   ~ GammaMS(0.04, 0.03)
    ρ_i ~ BetaMS(0.80, 0.08)
    ρ_m ~ BetaMS(0.30, 0.15)
    σ_m ~ GammaMS(0.25, 0.12)
end

ir_emp   = irf(lp_iv)
data_us  = TimeSeriesData(Y_us[:, 1:3]; varnames=["ygap", "infl", "ffr"])
prob_irf = EstimationProblem(
    hybrid_nk, obs_us, data_us;
    priors=bounds_pr, moments=ir_emp,
    theta0=[0.75, 0.65, 0.03, 0.82, 0.25, 0.25])
fit_dsge = estimate(prob_irf, IRFMatching(; horizon=13, weighting=:two_step,
                                          optimizer=:lbfgs, max_iter=400))
report(fit_dsge)
save_plot(plot_result(fit_dsge), "hybrid_nk_irf_matching_params.svg")

# 3. Compare empirical US LP-IV responses against fitted DSGE structural IRFs
ir_mod  = irf(fit_dsge.solution, 13)
dsge_us = hcat(ir_mod.values[:, 1, 1], 4.0 .* ir_mod.values[:, 2, 1], 4.0 .* ir_mod.values[:, 3, 1])
ir_comp = ImpulseResponse{Float64}(
    cat(ir_emp.values, dsge_us; dims=3),
    cat(ir_emp.ci_lower, dsge_us; dims=3),
    cat(ir_emp.ci_upper, dsge_us; dims=3),
    13, ["Output Gap", "Inflation", "Fed Funds"],
    ["Empirical LP-IV (Romer–Romer)", "Fitted Hybrid NK DSGE"], :analytical)
report(ir_comp)
save_plot(plot_result(ir_comp), "us_lp_iv_vs_dsge_irf.svg")
```

```text
 LP-IV Model (Stock & Watson 2018)

  Variables                      4
  Shock variable                 3
  Instruments                    1
  Horizon                       12
  Lags                           2
  Observations                 156
  First-stage F (min)        31.13
  First-stage F (max)        33.48
  Covariance            Newey-West

               Impulse Responses (shock: Fed Funds)

                   h=0       h=1       h=4        h=8       h=12

  Output Gap   0.2842*   0.3618*   -0.0296   -0.4015*   -0.1320*
  Inflation     0.1252    0.0571   -0.1890   -0.4814*   -0.6257*
  Fed Funds    1.0000*   1.6417*   0.5999*     0.0298    -0.3110

* 68% CI excludes zero (|IRF/SE| > 0.99)

        Montiel Olea-Pflueger Effective F

  Effective F                             33.48
  MOP critical value                      23.11
  Worst-case bias target                    10%
  Verdict                  instruments adequate
  Excluded instruments                        1
  HAC bandwidth                               5
  First-stage F (h=0)                     33.48

    DSGE Estimation — GMM

  Parameters               6
  Method        irf_matching
  J-statistic        39.5587
  J p-value           0.1682
  Converged              Yes
  Determined             Yes

                              Estimated Parameters

         Coef.   Std.Err.          z     P>|z|   68% CI Low   68% CI High

  h     0.9816     0.0084   116.3229   <0.0001       0.9732        0.9900   ***
  γ_p   1.0000     0.1891     5.2882   <0.0001       0.8119        1.1881   ***
  κ     0.0093     0.0043     2.1773    0.0295       0.0050        0.0135   **
  ρ_i   0.8677     0.0310    28.0323   <0.0001       0.8369        0.8985   ***
  ρ_m   0.2868     0.1334     2.1501    0.0315       0.1541        0.4194   **
  σ_m   0.3083     0.0223    13.8309   <0.0001       0.2862        0.3305   ***

Significance: *** p<0.01, ** p<0.05, * p<0.10

          DSGE Solution

  Variables                   4
  Shocks                      1
  Method                 gensys
  Existence                 Yes
  Uniqueness                Yes
  Stable eigenvalues          4
  Unstable eigenvalues        0
  Max |eigenvalue(G1)|   0.9490

  Steady State

  y   0.000000
  π   0.000000
  i   0.000000
  m   0.000000

  Impulse Response Functions

  Variables                3
  Shocks                   2
  Horizon     13 (h = 0..12)
  CI              analytical

               Shock: Empirical LP-IV (Romer–Romer)

                   h=0       h=1       h=4        h=8       h=12

  Output Gap   0.2842*   0.3618*   -0.0296   -0.4015*   -0.1320*
  Inflation     0.1252    0.0571   -0.1890   -0.4814*   -0.6257*
  Fed Funds    1.0000*   1.6417*   0.5999*     0.0298    -0.3110

                  Shock: Fitted Hybrid NK DSGE

                   h=0       h=1       h=4       h=8      h=12

  Output Gap   -0.0409   -0.0807   -0.1570   -0.1725   -0.1327
  Inflation    -0.0575   -0.1140   -0.2640   -0.3883   -0.4151
  Fed Funds     1.2186    1.3821    0.8690    0.2198   -0.1821

* CI excludes zero
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/plots/readme_lpiv_ar_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/plots/readme_lpiv_ar.svg">
  <img alt="Weak-instrument-robust Anderson–Rubin and 2SLS Wald confidence bands for US monetary LP-IV responses" src="docs/src/assets/plots/readme_lpiv_ar.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/plots/readme_lpiv_dsge_params_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/plots/readme_lpiv_dsge_params.svg">
  <img alt="Minimum-distance IRF-matching parameter estimates for the hybrid New Keynesian DSGE" src="docs/src/assets/plots/readme_lpiv_dsge_params.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/plots/readme_lpiv_dsge_irf_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/plots/readme_lpiv_dsge_irf.svg">
  <img alt="Empirical US Romer–Romer LP-IV impulse responses compared with fitted hybrid New Keynesian DSGE structural IRFs" src="docs/src/assets/plots/readme_lpiv_dsge_irf.svg" width="100%">
</picture>

</details>

---

## Features

### Data Architecture and Imputation

- **Unified Data Containers and Tabular Interoperability**
  - Observation-major time-series, longitudinal panel, cross-sectional survey (with observation labels and survey weights), and accounting-validated input-output containers with calendar-interval slicing and tabular interoperability
- **Reversible Transformation Pipelines**
  - Composable reversible data transformation pipelines (z-score, demean, min-max, interquartile, and median-absolute-deviation scaling, polynomial and broken-trend detrending, base-period index rebasing, and McCracken–Ng stationarity codes) reconstructing levels, confidence intervals, and impulse-response Jacobians
- **Temporal Operators, Frequency Conversion, and Alignment**
  - Gap- and entity-safe lags, leads, differences, annualized and year-over-year growth rates, rolling moments and correlations, temporal frequency aggregation, and econometric temporal disaggregation (Denton, Denton–Cholette, Chow–Lin, Fernández, and Litterman) alongside mixed-frequency calendar alignment and ragged-edge utilities
- **Cross-Sectional and Longitudinal Panel Preprocessing**
  - Cross-sectional dummy encoding, interactions, orthogonal polynomials, and survey-weighted quantile binning; longitudinal structural panel balancing, cross-container collapsing, unbalanced two-way high-dimensional fixed-effects demeaning, Arellano–Bover forward orthogonal deviations, Mundlak correlated-random-effects means, and staggered event-time builders
- **Outlier Screening, Missingness Diagnostics, and Imputation**
  - McCracken–Ng outlier screening and winsorization, structured missingness taxonomy, Little (1988) multivariate MCAR testing, unified domain- and edge-safe single imputation across curve and state-space Kalman smoothers, dynamic factor and EM-PCA models, predictive mean matching and chained equations (MICE), and nuclear-norm panel matrix completion (Athey et al. 2021), plus stochastic multiple imputation, Rubin (1987) and Barnard–Rubin (1999) small-sample pooling, and Li, Raghunathan, and Rubin (1991) joint Wald F-tests

### Univariate Time Series

- **Trend-Cycle Decomposition Filters**
  - Hodrick–Prescott (1997), Hamilton (2018) regression, Beveridge–Nelson (1981) permanent-transitory, Baxter–King (1999) approximate band-pass, and ideal frequency-domain band-pass filters
  - Boosted HP filter (Phillips and Shi 2021) with ADF, BIC, and fixed-iteration stopping criteria
- **Seasonal Adjustment (X-13ARIMA-SEATS)**
  - Pure-Julia seasonal adjustment implementing X-11 Henderson/moving-average decomposition (Findley et al. 1998; Dagum and Bianconcini 2016) and SEATS Wiener–Kolmogorov spectral signal extraction (Gómez and Maravall 1996)
  - TRAMO-style automatic regARIMA model identification with AICc selection, additive/level-shift/temporary-change outlier detection, and trading-day and Easter calendar adjustments
- **ARIMA, SARIMA, and Long-Memory ARFIMA**
  - AR, MA, ARMA, ARIMA, and seasonal SARIMA estimation via CSS, exact Kalman-filter MLE, and hybrid CSS-MLE (Box and Jenkins 1970) with automatic AIC/AICc/BIC order selection (Hyndman and Khandakar 2008) and analytical psi-weight forecast intervals
  - Fractionally integrated ARFIMA alongside semiparametric Geweke and Porter-Hudak (1983) log-periodogram and Robinson (1995) local Whittle long-memory estimators
- **Linear-Gaussian State-Space and Unobserved Components**
  - Prediction-error-decomposition Kalman MLE and Rauch–Tung–Striebel smoothing for arbitrary parameterized linear-Gaussian state-space systems (Harvey 1989; Durbin and Koopman 2012)
  - Structural unobserved-components models (local level, local linear trend, and Harvey 1989 Basic Structural Model with seasonal states), random-walk time-varying-parameter (TVP) regression, and Durbin and Koopman (2002) exact mean-correction state-space simulation smoothing
- **Conditional Heteroskedasticity (ARCH and GARCH Family)**
  - GARCH (Bollerslev 1986), EGARCH (Nelson 1991), and GJR-GARCH (Glosten, Jagannathan, and Runkle 1993) with normal, Student-t, and GED innovations; Gaussian QMLE for ARCH (Engle 1982), APARCH (Ding, Granger, and Engle 1993), IGARCH (Engle and Bollerslev 1986), and Component-GARCH (Engle and Lee 1999), all with Bollerslev–Wooldridge robust standard errors
  - Gaussian QMLE long-memory FIGARCH (Baillie, Bollerslev, and Mikkelsen 1996), FIEGARCH (Bollerslev and Mikkelsen 1996), and mixed-frequency GARCH-MIDAS (Engle, Ghysels, and Sohn 2013), paired with news impact curves, Engle and Ng (1993) sign-bias tests, and Nyblom (1989) stability tests
- **Bayesian Stochastic Volatility**
  - Auxiliary-mixture Gibbs sampler (Kim, Shephard, and Chib 1998) supporting basic, leverage, and heavy-tailed Student-t volatility specifications with multi-step predictive density forecasts
- **Spectral and Frequency-Domain Analysis**
  - Periodogram, Welch (1967) overlapping-segment, Daniell kernel-smoothed, and autoregressive spectral density estimation (Priestley 1981)
  - Cross-spectral coherence, phase, gain, and transfer functions; ACF, PACF, CCF, Fisher exact periodicity, and Bartlett cumulative periodogram white-noise tests
- **Regime-Switching Time Series**
  - Threshold regression and Self-Exciting Threshold Autoregression (SETAR) with Hansen (1996) bootstrap linearity tests and Hansen (2000) LR-inversion threshold confidence intervals
  - Logistic (LSTR1, LSTR2) and exponential (ESTR) smooth-transition autoregressions with Luukkonen, Saikkonen, and Teräsvirta (1988) LM tests and Teräsvirta (1994) sequential family selection
  - Multi-regime Markov-switching regression and MS-AR via the Hamilton (1989) forward filter and Kim (1994) backward smoother
- **Autoregressive Distributed Lag Models (ARDL and NARDL)**
  - Linear ARDL and asymmetric Nonlinear ARDL (Shin, Yu, and Greenwood-Nimmo 2014) with short-run, long-run, and dynamic cumulative multipliers
  - Conditional error-correction representation with asymptotic Pesaran, Shin, and Smith (2001) F- and t-bounds and finite-sample Narayan (2005) F-bounds cointegration tests
- **Mixed-Data Sampling Regression (MIDAS)**
  - Exponential-Almon, Beta, polynomial-Almon, and unrestricted U-MIDAS lag polynomials linking low-frequency targets to high-frequency predictors with autoregressive augmentation and direct multi-horizon forecasting (Ghysels, Sinko, and Valkanov 2007; Foroni, Marcellino, and Schumacher 2015)
- **Single-Equation Cointegrating Regression**
  - Fully Modified OLS (FMOLS; Phillips and Hansen 1990), Canonical Cointegrating Regression (CCR; Park 1992), and Dynamic OLS (DOLS; Saikkonen 1991; Stock and Watson 1993)
- **Forecast Evaluation and Combination**
  - Point forecast accuracy and Theil MSE decomposition (ME, MAE, RMSE, MAPE, sMAPE, MASE, Theil U1/U2) alongside Diebold and Mariano (1995) HLN, Clark and West (2007), Mincer and Zarnowitz (1969), and encompassing tests; probabilistic CRPS and PIT density calibration live in Quantile Factor Growth-at-Risk
  - Equal-weight, Bates and Granger (1969) inverse-MSE, and Granger and Ramanathan (1984) constrained least-squares forecast combinations

### Multivariate Time Series

- **Vector Autoregressions (VAR, Quantile VAR, and TVP-VAR)**
  - OLS VAR with AIC/BIC/HQ lag selection, companion stability checks, conditional path forecasting, and Granger causality (Sims 1980; Lütkepohl 2005)
  - Portnoy–Koenker interior-point Quantile VAR with structural quantile impulse responses, and drifting-coefficient Time-Varying Parameter VAR (TVP-VAR)
- **Bayesian Vector Autoregressions (BVAR, MF-VAR, and DSGE-VAR)**
  - Conjugate Normal–Inverse-Wishart and Litterman priors with Minnesota, sum-of-coefficients, and single-unit-root dummy observations (Litterman 1986; Bańbura, Giannone, and Reichlin 2010) and empirical-Bayes marginal-likelihood optimization (Giannone, Lenza, and Primiceri 2015)
  - Mixed-frequency state-space BVAR (MF-VAR) and Bayesian DSGE-VAR(λ) prior profiling and posterior estimation (Del Negro and Schorfheide 2004, 2007)
- **Vector Error Correction Models (VECM and SVEC)**
  - Johansen (1991) MLE and Engle and Granger (1987) two-step VECM with trace/max-eigenvalue rank selection and LR tests on cointegrating vectors, adjustment speeds, and weak exogeneity
  - Exact level-VAR conversion and permanent-transitory Structural VECM identification (King et al. 1991)
- **Dynamic Panel VAR**
  - First-difference and System GMM Panel VAR with Helmert forward orthogonal deviations, Windmeijer (2005) covariance correction, Hansen J-tests, Andrews and Lu (2001) MMSC lag/moment selection, and orthogonalized and generalized IRFs (Holtz-Eakin, Newey, and Rosen 1988; Pesaran and Shin 1998)
- **Structural Identification**
  - Recursive Cholesky / Wold causal ordering of contemporaneous impact responses (Sims 1980)
  - Short-run non-recursive restrictions on structural feedback and impact matrices (A, B, and AB models) via concentrated maximum likelihood (Sims 1986; Amisano and Giannini 1997)
  - Long-run cumulative impulse response restrictions for permanent-transitory decompositions (Blanchard and Quah 1989)
  - Horizon, lag-coefficient, and multi-horizon zero exclusion restrictions with global rank-and-order identification verification (Rubio-Ramírez, Waggoner, and Zha 2010)
  - Sign, elasticity, and magnitude restrictions via Haar-measure QR orthogonal rotations (Uhlig 2005; Rubio-Ramírez, Waggoner, and Zha 2010)
  - Joint zero and sign restrictions via importance sampling for frequentist and Bayesian SVARs (Arias, Rubio-Ramírez, and Waggoner 2018)
  - Narrative sign and historical shock-contribution restrictions on landmark episodes (Antolín-Díaz and Rubio-Ramírez 2018)
  - Penalty-function identification optimizing criterion functions over orthogonal rotations (Uhlig 2005; Mountford and Uhlig 2009)
  - External-instrument (Proxy SVAR) identification with weak-instrument Anderson–Rubin confidence sets (Stock and Watson 2012, 2018; Mertens and Ravn 2013)
  - Max-Share forecast-error variance identification over target horizons or frequency bands for news and business-cycle shocks (Uhlig 2004; Barsky and Sims 2011; Francis et al. 2014; Angeletos, Collard, and Dellas 2020)
  - Structural VECM permanent-transitory identification combining cointegration rank with long-run and short-run restrictions (King et al. 1991)
- **Statistical Identification (Non-Gaussian and Heteroskedastic SVAR)**
  - Non-Gaussian ICA (FastICA, JADE, SOBI, Matteson and Tsay 2017 distance covariance, Genest and Rémillard 2004 Cramér–von Mises, HSIC; Hyvärinen 1999), Lanne, Meitz, and Saikkonen (2017) ML, Student-t, mixture-normal, skew-normal/GMR pseudo-ML (Gouriéroux, Monfort, and Renne 2017), and higher-moment co-skewness/co-kurtosis GMM (Lanne and Luoto 2021; Keweloh 2021; Lewis 2025)
  - Heteroskedastic SVAR via Markov-switching covariance (Lanne, Lütkepohl, and Maciejowska 2010), GARCH-SVAR (Normandin and Phaneuf 2004), smooth-transition covariance (Lütkepohl and Netšunajev 2017), external volatility regimes (Rigobon 2003), Time-Varying Volatility SVAR (Lewis 2021), and Stochastic Volatility SVAR via Monte Carlo EM (Bertsche and Braun 2022)
- **Non-Fundamental Structural VARMA**
  - Causal invertible and non-invertible (non-fundamental) structural VARMA estimation via 2SLS-GMM and truncated pseudo-MLE (Gouriéroux, Monfort, and Renne 2020)
  - Schur filtering, Blaschke root-flipping observational-equivalence families, and Chen–Choi–Escanciano and Forni–Gambetti fundamentalness tests
- **Innovation Accounting**
  - Impulse response functions (IRF), forecast error variance decompositions (FEVD), and historical decompositions (HD) across frequentist, Bayesian, and set-identified models, with analytical Lütkepohl delta-method, residual, wild, and moving-block bootstrap bands (plus Kilian 1998 bias correction) for IRFs and posterior credible or identified-set bands for Bayesian and set-identified models
  - Fry–Pagan median-target and Inoue–Kilian modal-model summaries plus Giacomini and Kitagawa (2021) robust Bayesian prior-bounds inference
- **Local Projections**
  - Standard horizon-by-horizon LP (Jordà 2005) with Newey–West, White, and Driscoll–Kraay standard errors, and external-instrument LP-IV (Stock and Watson 2018) with weak-instrument Anderson–Rubin confidence sets
  - Penalized B-spline Smooth LP (Barnichon and Brownlees 2019), logistic state-dependent LP (Auerbach and Gorodnichenko 2013), propensity-score LP (Angrist, Jordà, and Kuersteiner 2018), structural multi-shock LP (Plagborg-Møller and Wolf 2021), and bias-corrected LP-FEVD (Gorodnichenko and Lee 2019)
- **Factor Models and FAVAR**
  - Static PCA with Bai and Ng (2002) information criteria and parametric DFM via two-step PCA and EM-Kalman smoothing (Stock and Watson 2002)
  - Frequency-domain, one-sided FHLZ, cointegrated I(1), and locally stationary time-varying GDFM (Forni et al. 2000, 2015; Barigozzi, Lippi, and Luciani 2020; Eichler, Motta, and von Sachs 2011) with dynamic rank tests (Hallin and Liška 2007; Onatski 2009, 2010; Ahn and Horenstein 2013) and real-time Eurocoin indicators
  - Quantile Factor Models and Growth-at-Risk density estimation with CRPS and PIT calibration (Chen, Dolado, and Gonzalo 2021), two-step and Bayesian FAVAR (Bernanke, Boivin, and Eliasz 2005), Quantile FAVAR (Korobilis and Schröder 2025), and Structural DFM
- **Mixed-Frequency Nowcasting**
  - Ragged-edge EM-Kalman DFM nowcasting with Mariano–Murasawa temporal aggregation (Bańbura and Modugno 2014), Large BVAR mixed-frequency nowcasting (Cimadomo et al. 2022), and monthly-to-quarterly Bridge Equations (Bańbura et al. 2023)
  - Exact Bańbura and Modugno (2014) vintage news decomposition attributing nowcast updates to historical revisions and individual indicator surprises across both DFM and BVAR
- **Multivariate Volatility (MGARCH)**
  - Constant Conditional Correlation (CCC-GARCH; Bollerslev 1990), Dynamic Conditional Correlation (DCC-GARCH and corrected cDCC; Engle 2002; Aielli 2013), and scalar/diagonal BEKK(1,1) (Engle and Kroner 1995) with multi-step covariance forecasting

### Structural Macroeconometrics

- **Equilibrium Modeling Language and Compiler**
  - Domain-agnostic block, model, agent, and directed-acyclic-graph economy composition with symbolic automatic first-order conditions, conditional expectations, complementarity constraints, pre-equilibrium information structures, and runtime-eval-free bytecode compilation
  - Built-in unconstrained and box- or inequality-constrained steady-state solvers (Dulmage–Mendelsohn block-triangular Tarjan SCC decomposition, sparse-LU affine detection, column-pivoted Dogleg QR, sequential quadratic programming, and interior-point nonlinear programming with sparse UMFPACK factorization), optional external NLP and mixed-complementarity solver extensions, and pre-calibrated benchmark economies
- **Perturbation Solvers, Recursive Preferences, and Macro-Finance**
  - First-order perturbation via static-eliminated single-QZ Gensys (Sims 2002), Blanchard and Kahn (1980), and Klein (2000), plus sparse symmetric state-compressed 2nd- and 3rd-order pruned perturbation with exact forward-state contractions, stochastic steady states, risky-steady-state IRFs, and exact augmented-Lyapunov moments (Schmitt-Grohé and Uribe 2004; Kim et al. 2008; Andreasen et al. 2018)
  - Epstein–Zin recursive preferences with overflow-free certainty-equivalent bytecode, asset-pricing moments (equity risk premia, Sharpe ratios, Hansen–Jagannathan bounds, real/nominal yield and term-premium curves; Bansal and Yaron 2004; Rudebusch and Swanson 2012; Basu and Bundick 2017), canonical minimal ABCD state-space representation, Poor Man's Invertibility Condition (Fernández-Villaverde et al. 2007), Komunjer–Ng transmission zeros, and Hansen and Sargent (2005) Wold innovations
- **Global Projection, Dynamic Programming, and OccBin Solvers**
  - Chebyshev tensor-product and Smolyak sparse-grid projection with Gauss–Hermite quadrature (Judd 1998), and Howard/Anderson-accelerated PFI and VFI (Coleman 1990; Walker and Ni 2011)
  - Compiled sparse-AD stacked-Newton deterministic perfect foresight with explicit-pairing complementarity bounds, permanent-shift boundary conditions, linear warm-start, and adaptive homotopy continuation, plus OccBin piecewise-linear occasionally binding constraints (Guerrieri and Iacoviello 2015)
- **Heterogeneous-Agent General Equilibrium (HANK) and Labor Search (DMP / HANK-SAM)**
  - One-asset EGM (Carroll 2006), two-asset Nested EGM (Kaplan, Moll, and Violante 2018), Discrete-Continuous EGM including dynamic discrete-choice rational inattention (Iskhakov et al. 2017), Young (2010) non-stochastic histograms, Khan and Thomas (2008) lumpy-investment firms, and Bewley-bank intermediaries
  - Sequence-Space Jacobian with fake-news and Ho–Kalman state-space reduction (Auclert et al. 2021), endogenous-gain HANK-RI, modular DMP and NK-SAM labor search blocks with aggregate-driven endogenous Markov transitions (Ravn and Sterk 2021), Reiter (2009) projection-perturbation, Winberry (2018) parametric density dynamics, and Krusell and Smith (1998) aggregate-law simulation
- **Sovereign Default and Endogenous Bond Pricing**
  - Open-world endogenous bond-pricing equilibrium blocks supporting discrete, interpolated, Chatterjee and Eyigungor (2012) long-term debt, and extreme-value taste-shock (Dvorkin et al. 2021) Markov-perfect sovereign debt equilibria (Arellano 2008; Hatchondo and Martinez 2009) with modular default costs, risk-neutral/risk-averse lenders, sovereign moments, debt Laffer curves, and default event studies
- **Continuous-Time Heterogeneous Agents (HJB–KFE)**
  - Upwind finite-difference Hamilton–Jacobi–Bellman and Kolmogorov–Forward stationary equilibrium and MIT-shock transition solvers for continuous-time Aiyagari and two-asset HANK economies (Achdou et al. 2022)
- **Overlapping-Generations Economies (OLG)**
  - Blanchard (1985) perpetual-youth OLG (including New Keynesian monetary extensions) and finite-cohort Auerbach–Kotlikoff life-cycle transition dynamics
- **Rational Inattention, Sticky Information, and Dispersed Information**
  - LQG steady-state rate-distortion Kalman filtering (Sims 2003, 2010; Luo 2008), dynamic LQG transition paths (Afrouzi and Yang 2021), multivariate general-equilibrium RI (Maćkowiak and Wiederholt 2009, 2015), exogenous dispersed information (Woodford 2003; Nimark 2008), and exact MA(∞) Sticky Information with CSE-deduplicated truncation and Whittle frequency-domain likelihood (Mankiw and Reis 2002; Meyer-Gohde 2010)
  - Maximum-likelihood and Bayesian estimation of marginal information costs, Coibion and Gorodnichenko (2015) forecast-revision rigidity tests, and discrete-choice Shannon multinomial logit with consideration-set identification and IIA diagnostics (Matějka and McKay 2015; Caplin, Dean, and Leahy 2019)
- **Classical and Bayesian Structural Estimation**
  - Modular observation-equation and prior specifications supporting Kalman and particle-filter likelihoods, adaptive-tempering SMC, nonlinear particle SMC², delayed-acceptance RWMH, and Laplace and Meng and Wong (1996) bridge-sampling marginal likelihoods (Herbst and Schorfheide 2015)
  - Vehtari et al. (2021) rank-normalized split-R-hat/ESS diagnostics, Iskrev (2010) Jacobian identification, Koop–Pesaran–Smith learning-rate checks, posterior predictive checks, IRF minimum-distance matching, and Euler/Lyapunov GMM and SMM
- **Policy Counterfactuals**
  - McKay and Wolf (2023) sufficient-statistics rule counterfactuals and optimal-policy projections (pegs, Taylor rules, NGDP/AIT targeting)
  - Barnichon and Mesters (2023) Optimal Policy Perturbations (OPP) with ZLB constraints and confidence sets, plus Caravello, McKay, and Wolf (2025) structural model banks, behavioral menus, and posterior model averaging
  - Leeper and Zha (2003) modesty diagnostics, Sims and Zha (1998) and Bernanke, Gertler, and Watson (1997) versus McKay and Wolf (2023) Lucas expectations-wedge decompositions, Hebden and Winkler (2024) active-set linear-complementarity Zero Lower Bound paths, and heterogeneous-agent sequence-space and empirical SVAR/LP counterfactual adapters

### Regression Econometrics

- **Linear and Instrumental-Variables Regression**
  - OLS and WLS with HC0–HC3 heteroskedasticity-robust, one-way cluster-robust, and Conley spatial-temporal HAC covariance (White 1980; MacKinnon and White 1985) and VIF diagnostics (multi-way cluster-robust covariance is supported in panel regression)
  - 2SLS, LIML, Fuller (1977) modified LIML, and k-class IV estimators with first-stage F-statistics, Anderson–Rubin weak-IV sets, and Sargan–Hansen overidentification tests
- **Simultaneous Equation Systems**
  - Feasible and iterated GLS for Seemingly Unrelated Regressions (SUR; Zellner 1962) with McElroy (1977) system R-squared, and Three-Stage Least Squares (3SLS; Zellner and Theil 1962)
- **Quantile, Penalized, and Outlier-Robust Regression**
  - Interior-point Quantile Regression (Koenker and Bassett 1978); coordinate-descent Ridge (Hoerl and Kennard 1970), LASSO (Tibshirani 1996), and Elastic Net (Zou and Hastie 2005) with cross-validated paths and stepwise/best-subset/GETS selection
  - Huber (1964) M-estimation, Tukey bisquare, and Yohai (1987) high-breakdown MM-estimation
- **Discrete, Ordered, and Multinomial Choice**
  - Binary Logit and Probit, Ordered Logit and Probit with Brant (1990) parallel-regression tests, and Multinomial Logit (McFadden 1974) with Hausman–McFadden IIA tests
  - Delta-method average marginal effects (AME), marginal effects at means (MEM), marginal effects at representative values (MER), and odds ratios
- **Limited Dependent Variable and Count Models**
  - Tobit censored regression (Tobin 1958) and truncated regression with McDonald–Moffitt decompositions, plus Heckman (1979) two-step and full-information MLE sample selection
  - Poisson and Negative Binomial-2 count regressions with overdispersion tests and incidence-rate ratios
- **Static and Dynamic Panel Regression**
  - Static and dynamic linear panel models (Wooldridge 2010): FE, RE, FD, Between, Mundlak (1978) / Chamberlain CRE, Arellano and Bond (1991) and Blundell and Bond (1998) dynamic GMM with Windmeijer (2005) finite-sample variance correction, one- and two-way cluster-robust, Driscoll–Kraay HAC, Beck–Katz PCSE, and Prais–Winsten AR(1) FGLS
  - Panel IV (including Hausman and Taylor 1981), Panel Logit/Probit (Pooled, Conditional FE, RE quadrature, CRE), Panel ARDL PMG/MG/DFE (Pesaran, Shin, and Smith 1999), and Panel FMOLS/DOLS (Pedroni 2000; Kao and Chiang 2000)
- **Difference-in-Differences, Event Studies, and Regression Discontinuity**
  - Staggered DiD: TWFE, Callaway and Sant'Anna (2021) with simultaneous uniform confidence bands and group-time ATT aggregations, Sun and Abraham (2021), Borusyak, Jaravel, and Spiess (2024), and de Chaisemartin and D'Haultfoeuille (2020), with Goodman-Bacon (2021) weight decompositions and Rambachan and Roth (2023) HonestDiD sensitivity bounds
  - Panel Event-Study LP (Acemoglu et al. 2019), Local Projection DiD (LP-DiD; Dube et al. 2025), and Sharp and Fuzzy Regression Discontinuity Designs (RDD)
- **Generalized and Simulated Method of Moments (GMM and SMM)**
  - One-step, two-step, iterated, and continuously updated (CUE) GMM (Hansen 1982) and SMM with Newey and West (1987) HAC optimal weighting and Hansen J-tests (Windmeijer 2005 finite-sample variance correction is implemented for dynamic panel GMM and Panel VAR GMM)
- **Nonparametric Estimation**
  - Covariate-adjusted binscatter (Cattaneo et al. 2024), Sheather and Jones (1991) plug-in and Silverman kernel density estimation, Nadaraya–Watson and Fan and Gijbels (1996) local-polynomial regression, Cleveland (1979) LOWESS, and B-spline regression

### Hypothesis Testing

- **Classical and Break-Robust Unit Root Tests**
  - ADF (Dickey and Fuller 1979), KPSS (Kwiatkowski et al. 1992), Phillips–Perron, Ng and Perron (2001) MZ, and Elliott, Rothenberg, and Stock (1996) DF-GLS and point-optimal tests
  - Zivot–Andrews single-break, Narayan and Popp (2010) two-break ADF, Lee and Strazicich (2003, 2013) one- and two-break LM, Fourier unit root and stationarity (Enders and Lee 2012; Becker, Enders, and Lee 2006), and seasonal HEGY tests (Hylleberg et al. 1990)
- **Variance Ratio and Explosive Bubble Detection**
  - Lo and MacKinlay (1988), Chow–Denning, Wright rank/sign, and wild-bootstrap variance-ratio tests
  - Right-tailed SupADF (SADF) and Generalized SupADF (GSADF) explosive bubble detection with backward SADF real-time date-stamping (Phillips, Wu, and Yu 2011; Phillips, Shi, and Yu 2015)
- **Cointegration Tests**
  - Johansen (1991) trace and max-eigenvalue system tests, Engle–Granger and Phillips–Ouliaris residual tests, Gregory and Hansen (1996) regime-shift cointegration, Hansen parameter-instability, and Park added-variable tests
- **Structural Break and Parameter Stability Tests**
  - Andrews (1993) SupWald/SupLM/SupLR unknown-breakpoint tests, Bai and Perron (1998) dynamic-programming multiple break dating and confidence intervals, CUSUM/CUSUM-of-squares, and Chow stability tests
  - Factor structural-break tests (Breitung and Eickmeier 2011; Chen, Dolado, and Gonzalo 2014; Han and Inoue 2015)
- **Panel Unit Root, Cointegration, and Diagnostic Tests**
  - First-generation (Levin, Lin, and Chu 2002; Im, Pesaran, and Shin 2003; Breitung; Maddala–Wu Fisher; Hadri) and second-generation cross-sectionally dependent panel unit root tests (Bai and Ng 2004 PANIC; Pesaran 2007 CIPS; Moon and Perron 2004)
  - Panel cointegration (Pedroni 1999, 2004; Kao 1999; Westerlund 2007; Fisher–Johansen), Dumitrescu and Hurlin (2012) heterogeneous causality, and Hausman, Breusch–Pagan LM, Pesaran CD, Wooldridge AR, and Modified Wald diagnostics
- **Residual, Distributional, and Independence Diagnostics**
  - Serial correlation (Breusch–Godfrey, Ljung–Box, Box–Pierce, Durbin–Watson), heteroskedasticity (White, Breusch–Pagan, Glejser, Harvey, ARCH-LM), Ramsey RESET, and nested LR/LM tests
  - Normality (Jarque–Bera, Mardia, Doornik–Hansen, Henze–Zirkler), EDF goodness-of-fit (KS, Lilliefors, CvM, Anderson–Darling, Watson), BDS nonlinear independence (Brock et al. 1996), two-sample tests, and Andrews (1991) / Newey and West (1994) / VARHAC long-run covariance

### Input-Output Economics

- **Classical Input-Output Models and Structural Decomposition**
  - Demand-driven Leontief (1936) and supply-driven Ghosh (1958) models, Type I and Type II multipliers, and Rasmussen (1956) backward/forward linkages (Miller and Blair 2009)
  - Additive two-polar and multiplicative Structural Decomposition Analysis (SDA), Dietzenbacher–Lahr hypothetical extraction, and RAS/GRAS biproportional matrix balancing
- **Environmental Satellites and Multi-Regional Trade Accounting (MRIO)**
  - Environmental stressor satellite accounts, direct/total intensity matrices, and consumption-based emission footprints
  - Multi-regional aggregation, Koopman, Wang, and Wei (2014) gross-export value-added decomposition, official archive downloaders for OECD ICIO, WIOD, EXIOBASE 3, and GLORIA, and built-in table parsers for OECD ICIO and WIOD (plus generic CSV/ZIP/XLSX parsing)
- **Nonlinear Production Networks**
  - Multi-factor nested-CES general-equilibrium production networks, Domar weights, Hulten's theorem, second-order nonlinear TFP shock propagation, and distorting wedge and misallocation decompositions (Baqaee and Farhi 2019)

### Runtime Infrastructure

- **Publication Reporting and Tabular Interoperability**
  - Switchable plain-text, LaTeX, and HTML estimation and summary tables, side-by-side multi-model comparison tables, universal StatsAPI.jl and Tables.jl integration with direct CSV export, and automatic American Economic Association (AEA) bibliographic citations in plain text, BibTeX, LaTeX, and HTML
- **Interactive and Static Publication Graphics**
  - Self-contained offline interactive D3.js HTML figures alongside lossless pure-Julia static SVG, PNG, and PDF export in light and dark themes
- **Checksummed Serialization and Provenance**
  - SHA-256 checksummed JLD2 model archives and thread-count-invariant reproducibility manifests capturing RNG state, environment metadata, and executable replication scripts

### Bundled Benchmark Datasets

Twenty ready-to-use offline datasets included out of the box (23 loader keys; see [DATA_LICENSES.md](DATA_LICENSES.md)):

- **Macroeconomic Time Series**: FRED-MD (114 US federal public-domain monthly series; McCracken and Ng 2016), FRED-QD (226 US federal public-domain quarterly series; McCracken and Ng 2020), Federal Reserve Board H.10/H.15 daily foreign-exchange rates and Treasury yields, US Census and BEA not-seasonally-adjusted monthly retail sales, housing starts, and quarterly real GDP, US monetary-policy shocks (McKay and Wolf 2023), Johansen–Juselius Danish money demand, Hamilton (1989) US GNP, and Nile river flow
- **Longitudinal Panels**: Penn World Table 10.01 (CC-BY-4.0; Feenstra, Inklaar, and Timmer 2015), Acemoglu et al. (2019) democracy-growth panel, Callaway and Sant'Anna (2021) county minimum-wage panel, BLS National Longitudinal Survey of Young Women wage panel, and Grunfeld (1958) firm investment panel
- **Cross-Section and Input-Output**: Mroz (1987) labor-supply cross-section, Brownlee stack-loss data, Ludwig and Miller (2007) Head Start regression-discontinuity county benchmark, US Census County Business Patterns and Gazetteer spatial establishment cross-section (paired with BEA and BLS county accounts), US BEA 15-sector 2017 and 2022 input-output accounts with BLS employment and EPA carbon satellites, 5-region World Input-Output Database multi-regional accounts (CC-BY-4.0; Timmer et al. 2015), and Miller and Blair (2009) two-sector illustrative input-output table

---

## Citation

If you use **MacroEconometricModels.jl** in academic work, please cite the software package (machine-readable metadata in [CITATION.cff](CITATION.cff) and [CITATION.bib](CITATION.bib)):

```bibtex
@misc{chung2026macroeconometricmodels,
  author    = {Chung, Wookyung},
  title     = {{MacroEconometricModels.jl}},
  year      = {2026},
  doi       = {10.5281/zenodo.18439170},
  url       = {https://doi.org/10.5281/zenodo.18439170},
  publisher = {Zenodo}
}
```

To cite the underlying econometric papers for any estimated model or test at runtime in AEA plain text, BibTeX, LaTeX, or HTML:

```julia
refs(model; format=:bibtex)
```

---

## License

`MacroEconometricModels.jl` is licensed under the **GNU General Public License v3.0 (`GPL-3.0-only`)** — see [LICENSE](LICENSE).

- **Bundled Datasets**: Distributed independently under their own public-domain statuses or data licenses (including `CC-BY-4.0` for Penn World Table 10.01 and US federal public-domain subsets for FRED-MD/FRED-QD) — see [DATA_LICENSES.md](DATA_LICENSES.md).
- **Third-Party Assets, Optional Solvers, and Downstream Redistribution**: Vendored assets (`d3.v7.min.js` ISC, X-13 US Government work port), optional weak dependencies (`Ipopt`, `PATHSolver`, `NonlinearSolve`, `XLSX`, `ZipFile`), and mandatory `LocalPreferences.toml` settings (`[LinearSolve] LoadMKL_JLL = false`, `[FFTW] provider = "fftw"`) for downstream `GPL-3.0-only` binary distributors (e.g., `PackageCompiler`) are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

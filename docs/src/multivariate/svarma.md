# [Non-Fundamental SVARMA](@id svarma)

Structural vector autoregressive moving-average (SVARMA) models with non-Gaussian shocks recover causal (stationary-AR) invertible and non-invertible (non-fundamental) structural representations that arise under economic foresight, fiscal or technology news, and information rigidities [lippi_reichlin1994, gourieroux_monfort_renne2020](@cite). This entry documents strong SVARMA estimation across Blaschke root regimes (`estimate_svarma`), ordered-Schur shock filtering (`ssvarma_filter_shocks`), Blaschke root enumeration (`fundamentalness_regime`, `blaschke_representations`), and formal tests for non-fundamentalness and informational sufficiency (`test_fundamentalness`, `test_sufficient_information`).

## Syntax

```julia
svarma = estimate_svarma(Y, p, q=1; method=:pml, distribution=:student_t,
                         k_iv=p + 3, cov_type=:auto, max_iter=500,
                         tol=max(1e-6, default_abstol(T)), n_starts=3,
                         varnames=nothing, shock_names=nothing,
                         rng=Random.default_rng(), seed=nothing)
svarma = estimate_svarma(d::TimeSeriesData, p, q=1; kwargs...)

filt   = MacroEconometricModels.ssvarma_filter_shocks(svarma; tol=1e-8)
reg    = fundamentalness_regime(svarma.Theta, svarma.C; tol=1e-8)
bl_all = blaschke_representations(svarma.Theta, svarma.C; tol=1e-8)

ft     = test_fundamentalness(model; max_lag=6, moments=[:skew, :kurt],
                              n_boot=499, rng=Random.default_rng(), seed=nothing)
si     = test_sufficient_information(model, X_panel; r_max=4, p_f=4)
```

## Quick Start

```@setup svarma_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260417)
qd = load_example(:fred_qd)
# Lippi-Reichlin labor productivity and real GDP growth (1960Q1 to 2019Q4, T = 240)
prod_vars = ["OPHNFB", "GDPC1"]
prod_ts = extract_balanced(apply_tcode(qd[:, prod_vars])["1960Q1" => "2019Q4", :])
Y_prod = 400.0 .* to_matrix(prod_ts)

# Broader FRED-QD macro panel aligned to mp_shocks (1969Q1 to 2007Q4, T = 156)
mp = load_example(:mp_shocks)
mp_sub = mp["1969Q1" => "2007Q4", ["ygap", "infl", "ffr"]]
var_mp = estimate_var(mp_sub, 2)
info_vars = [
    "PCECC96", "GPDIC1", "INDPRO", "PAYEMS", "UNRATE", "HOUST",
    "CPIAUCSL", "PCECTPI", "GS1", "GS10", "T5YFFM", "M2REAL",
]
X_info = to_matrix(apply_tcode(qd[:, info_vars])["1969Q1" => "2007Q4", :])
```

Estimate a strong non-Gaussian SVARMA(1, 1) model via two-step instrumental-variable GMM (`method=:gmm`) on quarterly US nonfarm business labor productivity (`OPHNFB`) and real GDP (`GDPC1`) growth from `FRED-QD` [lippi_reichlin1994, mccracken_ng2020](@cite):

```@example svarma_page
svarma_gmm = estimate_svarma(Y_prod, 1, 1; method=:gmm, max_iter=200,
                             varnames=["Productivity", "Output"],
                             shock_names=["Technology", "Demand"], rng=rng)
report(svarma_gmm)
```

## Model Specification

A strong non-Gaussian SVARMA(``p, q``) system relates observables ``y_t \in \mathbb{R}^n`` to autoregressive lags and moving-average structural shocks ``\eta_t`` with mutually independent non-Gaussian marginals [gourieroux_monfort_renne2020](@cite):

```math
y_t = \mu + \sum_{k=1}^{p} \Phi_k y_{t-k} + \varepsilon_t + \sum_{j=1}^{q} \Theta_j \varepsilon_{t-j}, \qquad \varepsilon_t = C \eta_t, \qquad \eta_{i,t} \overset{\text{ind.}}{\sim} f_i(\cdot;\, \psi_i)
```

where:
- ``\Phi_1, \ldots, \Phi_p \in \mathbb{R}^{n \times n}`` are causal autoregressive matrices with all roots strictly outside the unit circle (stationary AR polynomial; non-causal AR roots are not estimated),
- ``\Theta_1, \ldots, \Theta_q \in \mathbb{R}^{n \times n}`` are moving-average matrices whose companion eigenvalues ``\lambda_m(\Theta)`` determine whether the system is `:fundamental` (all ``|\lambda_m| < 1``), `:mixed_nonfundamental` (eigenvalues both inside and outside the unit disk), or `:purely_nonfundamental` (all ``|\lambda_m| > 1``),
- ``C \in \mathbb{R}^{n \times n}`` is the structural impact matrix mapping unit-variance independent shocks ``\eta_t`` into MA innovations ``\varepsilon_t``.

Gaussian autocovariances cannot distinguish between second-order-equivalent representations related by Blaschke matrix flips across the unit circle [lippi_reichlin1994](@cite). Under non-Gaussianity, the truncated Gouriéroux–Monfort–Renne (GMR) log-likelihood includes the Jacobian of the unstable MA roots and strictly separates the true non-fundamental regime from its fundamental mirror image:

```math
\ell_{\mathrm{GMR}}(\Phi, \Theta, C, \psi) = \sum_{t} \sum_{i=1}^{n} \log f_i\!\left(\hat{\eta}_{i,t};\, \psi_i\right) - T_{\mathrm{eff}}\!\left(\log |\det C| + \sum_{|\lambda_m(\Theta)| > 1} \log |\lambda_m(\Theta)|\right)
```

where:
- ``\hat{\eta}_t`` are structural shocks recovered by `ssvarma_filter_shocks` via ordered real Schur decoupling (propagating stable roots forward in time and unstable roots backward in time),
- the Jacobian correction ``\sum_{|\lambda_m(\Theta)| > 1} \log |\lambda_m(\Theta)|`` ensures likelihood comparisons across fundamental, mixed, and purely non-fundamental Blaschke basins remain exact.

## Empirical Usage

### Pseudo-Maximum Likelihood Across Blaschke Regimes

With `method=:pml` (default), `estimate_svarma` initializes from the two-step 2SLS-GMM estimator, enumerates second-order-equivalent Blaschke root configurations via `blaschke_representations`, and maximizes the GMR Student-``t`` pseudo-log-likelihood across basins to select the unique root regime supported by higher-order shock dynamics:

```@example svarma_page
svarma_pml = estimate_svarma(Y_prod, 1, 1; method=:pml,
                             distribution=:student_t, n_starts=1,
                             max_iter=500, tol=1e-4,
                             varnames=["Productivity", "Output"],
                             shock_names=["Technology", "Demand"], rng=rng)
report(svarma_pml)
```

Passing the fitted `SVARMAModel` to `irf` traces out structural impulse responses under the estimated fundamental or non-fundamental MA polynomial:

```@example svarma_page
ir_ma = irf(svarma_pml, 12)
report(ir_ma)
```

### Higher-Moment Fundamentalness Testing

Before relying on a standard finite-order VAR, researchers can directly test whether reduced-form VAR residuals behave as fundamental innovations. `test_fundamentalness` implements the higher-moment martingale-difference test of [chen_choi_escanciano2017](@citet) checking whether lagged innovations predict nonlinear third- and fourth-order moments of current innovations:

```@example svarma_page
var_approx = estimate_var(Y_prod, 3; varnames=["Productivity", "Output"])
ft_res = test_fundamentalness(var_approx; max_lag=4, n_boot=99, rng=rng)
report(ft_res)
```

### Informational Sufficiency Testing

Complementing the higher-moment test, `test_sufficient_information` implements the [forni_gambetti2014](@citet) orthogonality test checking whether principal components extracted from a 12-series `FRED-QD` macroeconomic panel Granger-cause the residuals of a three-variable US monetary VAR (`ygap`, `infl`, `ffr`, 1969Q1–2007Q4):

```@example svarma_page
si_res = test_sufficient_information(var_mp, X_info; r_max=3, p_f=2)
report(si_res)
```

Rejection by `test_fundamentalness` signals that a finite-order VAR omits non-fundamental news dynamics that `estimate_svarma` can capture directly, while rejection by `test_sufficient_information` indicates that external factor information (such as a [Factor-Augmented VAR](@ref favar)) Granger-causes the VAR residuals.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:pml` | SVARMA estimator (`:pml` Student-``t`` pseudo-ML, `:ml` full parametric ML, or `:gmm` two-step 2SLS-GMM). |
| `distribution` | `Symbol` | `:student_t` | Marginal shock family for `:pml` and `:ml` (`:student_t`, `:mixture_normal`, or `:skew_normal`). |
| `k_iv` | `Int` | `p + 3` | Deepest instrument lag order used in the first-stage 2SLS-GMM initializer. |
| `cov_type` | `Symbol` | `:auto` | Asymptotic covariance estimator (`:auto` sandwich for `:pml` and inverse Hessian for `:ml`, or explicit `:hessian`, `:sandwich`, `:opg`). |
| `max_iter` | `Int` | `500` | Maximum optimizer iterations per Blaschke basin and start. |
| `tol` | `Real` | `1e-6` | Optimization convergence tolerance (floored at `default_abstol(T)`). |
| `n_starts` | `Int` | `3` | Multi-start initializations per distinct Blaschke root basin. |
| `varnames` | `Union{Nothing,AbstractVector{<:AbstractString}}` | `nothing` | Optional variable names (inherited from `TimeSeriesData`). |
| `shock_names` | `Union{Nothing,AbstractVector{<:AbstractString}}` | `nothing` | Optional structural shock names. |
| `max_lag` | `Int` | `6` | Maximum lag order for higher-moment autocorrelation in `test_fundamentalness`. |
| `moments` | `Vector{Symbol}` | `[:skew, :kurt]` | Nonlinear test moments in `test_fundamentalness` (`:skew`, `:kurt`, or both). |
| `n_boot` | `Int` | `499` | Wild/bootstrap replications for `test_fundamentalness` p-values. |
| `r_max` | `Int` | `4` | Maximum principal components extracted from `X_panel` in `test_sufficient_information`. |
| `p_f` | `Int` | `4` | Number of factor lags included in `test_sufficient_information` orthogonality regressions. |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for starts and bootstrap tests. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible estimation. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `SVARMAModel{T}` | `Y`, `p`, `q`, `mu`, `Phi`, `Theta`, `C`, `shocks`, `ma_eig_re`, `ma_eig_im`, `regime`, `gmr_region`, `distributions`, `dist_params`, `loglik`, `aic`, `bic`, `varnames`, `shock_names`, `converged`, `method`, `vcov`, `se` | `ssvarma_filter_shocks`, `irf`, `test_fundamentalness`, `test_sufficient_information`, `report` |
| `FundamentalnessTestResult{T}` | `statistic`, `pvalue`, `lag_statistics`, `lag_pvalues`, `moment_statistics`, `moment_pvalues`, `max_lag`, `moments`, `n_boot`, `n`, `p`, `nobs`, `model_type` | `pvalue`, `nobs`, `dof`, `report` |
| `SufficientInformationTestResult{T}` | `statistic`, `pvalue`, `wald_statistic`, `wald_pvalue`, `r_max`, `p_f`, `n`, `nobs`, `df`, `r_grid`, `f_statistics`, `f_pvalues`, `wald_statistics`, `wald_pvalues` | `pvalue`, `nobs`, `dof`, `report` |

## Methodology

### Ordered Real Schur Decoupling

Because naively inverting a non-fundamental MA polynomial ``\Theta(L)`` backward in time explodes exponentially along roots outside the unit disk, `ssvarma_filter_shocks` computes an ordered real Schur factorization of the MA companion matrix, splitting the state into a stable subspace filtered forward from ``t = 1`` to ``T_{\mathrm{eff}}`` and an unstable subspace filtered backward from ``t = T_{\mathrm{eff}}`` to ``1`` [gourieroux_monfort_renne2020](@cite). `blaschke_representations` systematically flips complex-conjugate or real roots across the unit circle so `estimate_svarma` explores every admissible GMR region before maximizing the exact root-adjusted log-likelihood.

### Error Diagnostics

- Non-finite data, negative `p`, `q < 1`, invalid `method` or `distribution` symbols, or insufficient sample length relative to `p`, `q`, and `k_iv` throw `ArgumentError`.
- MA roots lying numerically on the unit circle (``||\lambda_m(\Theta)| - 1| \le \text{tol}``) prevent unique forward/backward Schur splitting and throw `ArgumentError` or `SingularSystemError`.
- Non-positive `max_lag`, `n_boot`, `r_max`, or `p_f`, or panel row mismatches in `test_sufficient_information` throw `ArgumentError` or `DimensionMismatch`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Non-Gaussian SVAR](@ref svar_nongaussian), [Heteroskedasticity-Based SVAR](@ref svar_heteroskedastic), [Factor-Augmented VAR](@ref favar), [State-Space Invertibility Diagnostics](@ref abcd_invertibility), [Multivariate Time Series API](@ref api_multivariate).

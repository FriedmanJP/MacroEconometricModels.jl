# [Multivariate GARCH Models](@id mgarch)

Multivariate GARCH models jointly estimate time-varying conditional variances and covariances ``H_t \in \mathbb{R}^{n \times n}`` for vector return or macroeconomic shock series while preserving positive semidefiniteness across every period. This page covers Constant Conditional Correlation (`estimate_ccc`), Dynamic Conditional Correlation with optional Aielli consistency correction (`estimate_dcc`), variance-targeted scalar and diagonal BEKK (`estimate_bekk`), path accessors (`covariances`, `correlations`, `variances`), multi-step covariance forecasting (`forecast`), and the multivariate GARCH simulator (`dgp_mgarch`). Univariate volatility models live on [Univariate Volatility & Stochastic Volatility](@ref volatility).

```@setup mgarch
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(10)

sim_dcc  = dgp_mgarch(rng; kind=:dcc, n_vars=2, T=150,
                      R=[1.0 0.45; 0.45 1.0], a=0.06, b=0.88, burn=40)
Y_dcc    = sim_dcc.Y

sim_bekk = dgp_mgarch(rng; kind=:bekk, n_vars=2, T=150, burn=40)
Y_bekk   = sim_bekk.Y
```

## Syntax

```julia
# Constant Conditional Correlation, Dynamic Conditional Correlation (DCC / cDCC), and BEKK
m = estimate_ccc(Y, p=1, q=1)
m = estimate_dcc(Y, p=1, q=1; correction=:none, max_iter=2000)
m = estimate_bekk(Y; kind=:scalar, max_iter=nothing)

# Conditional covariance, correlation, and variance path accessors
H = covariances(m)      # n × n × T conditional covariance matrices
R = correlations(m)     # n × n × T conditional correlation matrices
V = variances(m)        # T × n conditional variance matrix

# Multi-step covariance forecasting and synthetic DGP
fc  = forecast(m, h)    # MGARCHForecast with .covariance :: Array{T,3} (n × n × h)
sim = dgp_mgarch(rng=Random.default_rng(); kind=:ccc, n_vars=2, T=1000,
                 R=[1.0 0.4; 0.4 1.0], a=0.05, b=0.9,
                 C=nothing, A=nothing, B=nothing, burn=200, seed=nothing)
```

`estimate_ccc`, `estimate_dcc`, and `estimate_bekk` also accept multi-column `TimeSeriesData` containers directly.

## Quick Start

Estimate a Constant Conditional Correlation `CCC-GARCH(1,1)` model:

```@example mgarch
m_ccc = estimate_ccc(Y_dcc)
report(m_ccc)
```

Estimate an Engle (2002) Dynamic Conditional Correlation `DCC-GARCH(1,1)` model and inspect its correlation dynamics `(a, b)`:

```@example mgarch
m_dcc = estimate_dcc(Y_dcc; max_iter=150)
report(m_dcc)
```

Estimate a variance-targeted scalar `BEKK(1,1)` model directly on the multivariate covariance path:

```@example mgarch
m_bekk = estimate_bekk(Y_bekk; kind=:scalar, max_iter=150)
report(m_bekk)
```

## Specification & Usage

### Constant & Dynamic Conditional Correlation (CCC, DCC & cDCC)

Correlation-decomposed MGARCH models [bollerslev1990](@cite), [engle2002dcc](@cite), [aielli2013](@cite) factor the ``n \times n`` conditional covariance matrix into univariate conditional standard deviations and a conditional correlation matrix:

```math
H_t = D_t R_t D_t, \qquad D_t = \operatorname{diag}\bigl(\sigma_{1,t}, \dots, \sigma_{n,t}\bigr), \qquad z_t = D_t^{-1}\varepsilon_t
```

```math
Q_t = (1 - a - b)\bar{Q} + a\, u_{t-1} u_{t-1}' + b\, Q_{t-1}, \qquad R_t = \operatorname{diag}(Q_t)^{-1/2} Q_t \operatorname{diag}(Q_t)^{-1/2}
```

where:
- ``\sigma_{i,t}^2`` is estimated per series via univariate `estimate_garch(Y[:, i], p, q)` [bollerslev1986](@cite) and stored in `m.margins`
- ``\bar{Q} = T^{-1}\sum_{t=1}^{T} z_t z_t'`` is the correlation-targeting matrix of standardized residuals
- `CCC` (`estimate_ccc`) fixes ``R_t \equiv R = \operatorname{diag}(\bar{Q})^{-1/2}\bar{Q}\operatorname{diag}(\bar{Q})^{-1/2}``, corresponding to the nested special case ``a = b = 0``
- `DCC` (`estimate_dcc(...; correction=:none)`) sets ``u_t = z_t`` with ``a, b \ge 0`` and ``a + b < 1``
- `cDCC` (`estimate_dcc(...; correction=:aielli)`) replaces ``u_t`` with ``q_t^* = \operatorname{diag}(Q_t)^{1/2} z_t``, eliminating the standard-DCC correlation-targeting intercept bias [aielli2013](@cite)

Comparing CCC, standard DCC, and Aielli cDCC on the simulated bivariate return series verifies positive semidefiniteness, correlation bounds, and log-likelihood nesting:

```@example mgarch
m_cdcc = estimate_dcc(Y_dcc; correction=:aielli, max_iter=150)
R_dcc  = correlations(m_dcc)
H_dcc  = covariances(m_dcc)
min_eig_dcc = minimum(minimum(eigen(Symmetric(H_dcc[:, :, t])).values) for t in 1:size(H_dcc, 3))
(ccc_ll = round(loglikelihood(m_ccc); digits=2),
 dcc_ll = round(loglikelihood(m_dcc); digits=2),
 cdcc_ll = round(loglikelihood(m_cdcc); digits=2),
 dcc_ab = round.(coef(m_dcc); digits=4),
 cdcc_ab = round.(coef(m_cdcc); digits=4),
 corr_range = round.(extrema(R_dcc[1, 2, :]); digits=3),
 min_eig = round(min_eig_dcc; digits=5))
```

Because DCC nests CCC at ``a = b = 0``, `loglikelihood(m_dcc) >= loglikelihood(m_ccc)` holds up to optimizer tolerance, every ``R_{12,t}`` stays strictly inside ``[-1, 1]``, and every ``H_t`` along the path is strictly positive definite (`min_eig > 0`).

### Scalar & Diagonal BEKK(1,1)

Unlike CCC and DCC, BEKK(1,1) [engle_kroner1995](@cite) models the conditional covariance matrix ``H_t`` directly in a single joint QMLE step without separate univariate margins (`m.margins` is empty). Variance targeting fixes the constant intercept so the unconditional covariance equals the sample covariance ``\bar{\Sigma}`` of demeaned returns ``\varepsilon_t = y_t - \hat{\mu}``:

```math
\begin{aligned}
\text{Scalar BEKK}: \quad & H_t = (1 - a - b)\bar{\Sigma} + a\,\varepsilon_{t-1}\varepsilon_{t-1}' + b\, H_{t-1} \\
\text{Diagonal BEKK}: \quad & H_t = \tilde{C} + A\,\varepsilon_{t-1}\varepsilon_{t-1}' A + B\, H_{t-1} B, \qquad \tilde{C} = \bar{\Sigma} \odot \bigl(\mathbf{1}\mathbf{1}' - aa' - bb'\bigr)
\end{aligned}
```

where:
- ``a, b \ge 0`` with ``a + b < 1`` in scalar BEKK (`kind=:scalar`), yielding two dynamic parameters regardless of ``n``
- ``A = \operatorname{diag}(a_1, \dots, a_n)`` and ``B = \operatorname{diag}(b_1, \dots, b_n)`` with ``a_i^2 + b_i^2 < 1`` in diagonal BEKK (`kind=:diagonal`), yielding ``2n`` dynamic parameters
- ``\odot`` denotes the Hadamard product; positive semidefiniteness of ``H_t`` holds by construction across the entire path

Note that for `kind === :bekk`, `m.R` and `correlations(m)` store the constant unconditional targeting correlation ``\bar{R}``, while time-varying implied BEKK correlations are recovered directly from ``H_{ij,t} / \sqrt{H_{ii,t} H_{jj,t}}`` via `covariances(m)`:

```@example mgarch
m_bekk_d = estimate_bekk(Y_bekk; kind=:diagonal, max_iter=150)
H_bd = covariances(m_bekk_d)
V_bd = variances(m_bekk_d)
imp_corr = [H_bd[1, 2, t] / sqrt(V_bd[t, 1] * V_bd[t, 2]) for t in 1:size(H_bd, 3)]
min_eig_bd = minimum(minimum(eigen(Symmetric(H_bd[:, :, t])).values) for t in 1:size(H_bd, 3))
(scalar_params = round.(coef(m_bekk); digits=4),
 diag_params = round.(coef(m_bekk_d); digits=4),
 diag_se = round.(stderror(m_bekk_d); digits=4),
 implied_corr_range = round.(extrema(imp_corr); digits=3),
 min_eig = round(min_eig_bd; digits=5))
```

Diagonal BEKK allows heterogeneous own-volatility persistence across series (`a1, a2, b1, b2`) while preserving positive semidefinite covariances and delivering second-stage QML sandwich standard errors through `stderror(m_bekk_d)`.

### Conditional Covariance Forecasting & Visualization

`forecast(m::MGARCHModel, h)` projects the ``n \times n`` conditional covariance matrix ``h`` steps ahead using deterministic recursions matched to each model class:

```math
\begin{aligned}
\text{CCC}: \quad & \hat{H}_{T+k} = \hat{D}_{T+k} R \hat{D}_{T+k} \\
\text{DCC}: \quad & \hat{Q}_{T+k} = \bigl(1 - (a + b)^{k-1}\bigr)\bar{R} + (a + b)^{k-1} Q_{T+1}, \qquad \hat{H}_{T+k} = \hat{D}_{T+k}\hat{R}_{T+k}\hat{D}_{T+k} \\
\text{Scalar BEKK}: \quad & \hat{H}_{T+k} = (1 - a - b)\bar{\Sigma} + (a + b)\hat{H}_{T+k-1} \quad (k \ge 2)
\end{aligned}
```

where:
- ``\hat{D}_{T+k} = \operatorname{diag}(\sqrt{\hat{h}_{1,T+k}}, \dots, \sqrt{\hat{h}_{n,T+k}})`` holds exact analytic multi-step univariate GARCH(``p, q``) variance forecasts for each margin
- ``Q_{T+1}`` is updated from the final in-sample standardized residual ``z_T`` (with Aielli scaling under `correction=:aielli`) and ``\hat{R}_{T+k} = \operatorname{diag}(\hat{Q}_{T+k})^{-1/2}\hat{Q}_{T+k}\operatorname{diag}(\hat{Q}_{T+k})^{-1/2}``
- for diagonal BEKK at ``k \ge 2``, ``\mathbb{E}[A \varepsilon_{T+k-1}\varepsilon_{T+k-1}' A] = (aa') \odot \hat{H}_{T+k-1}`` iterates deterministically toward ``\bar{\Sigma}``

Forecasting six steps ahead from DCC and BEKK fits and checking mean reversion:

```@example mgarch
fc_dcc  = forecast(m_dcc, 6)
fc_bekk = forecast(m_bekk, 6)
report(fc_dcc)
```

```@example mgarch
(dcc_cov_h1 = round.(fc_dcc.covariance[:, :, 1]; digits=4),
 dcc_cov_h6 = round.(fc_dcc.covariance[:, :, 6]; digits=4),
 bekk_var1_h1_h6 = round.([fc_bekk.covariance[1, 1, 1], fc_bekk.covariance[1, 1, 6]]; digits=4))
```

Pairwise time-varying correlation paths and date-``t`` covariance heatmaps render through `plot_result`:

```julia
plot_result(m_dcc; view=:correlations)
plot_result(m_dcc; view=:covariance_heatmap, at=size(Y_dcc, 1))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `p` / `q` | `Int` | `1` / `1` | Positional optional GARCH and ARCH margin orders for `estimate_ccc` and `estimate_dcc` |
| `correction` | `Symbol` | `:none` | DCC correlation recursion in `estimate_dcc`: `:none` (Engle 2002) or `:aielli` (Aielli 2013 cDCC) |
| `kind` | `Symbol` | `:scalar` (`estimate_bekk`), `:ccc` (`dgp_mgarch`) | BEKK parameterization (`:scalar` or `:diagonal`) or simulator family (`:ccc`, `:dcc`, `:bekk`) |
| `max_iter` | `Union{Int,Nothing}` | `2000` (`estimate_dcc`), `nothing` (`estimate_bekk`) | Second-stage Nelder–Mead iteration cap (`nothing` selects `3000` for scalar and `5000` for diagonal BEKK) |
| `n_vars` | `Int` | `2` | Number of series simulated by `dgp_mgarch` |
| `T` / `burn` | `Int` | `1000` / `200` | Retained sample length and discarded burn-in periods in `dgp_mgarch` |
| `R` | `AbstractMatrix` | `[1.0 0.4; 0.4 1.0]` | Target correlation matrix for `:ccc` and `:dcc` simulations in `dgp_mgarch` |
| `a` / `b` | `Float64` | `0.05` / `0.9` | DCC correlation news and persistence parameters in `dgp_mgarch` |
| `C` / `A` / `B` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` BEKK intercept, news, and persistence matrices in `dgp_mgarch` |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional deterministic seed for `dgp_mgarch` |

## Stored Results

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `MGARCHModel{T}` | `Y` (``T \times n``), `mu`, `margins` (`Vector{GARCHModel{T}}`, empty for BEKK), `H` (``n \times n \times T``), `R` (`Matrix{T}` for CCC/BEKK, `Array{T,3}` for DCC), `Rbar`, `params`, `param_names`, `param_vcov`, `loglik`, `aic`, `bic`, `kind` (`:ccc`/`:dcc`/`:bekk`), `correction` (`:none`/`:aielli`), `bekk_kind` (`:none`/`:scalar`/`:diagonal`), `converged`, `n` | `report`, `covariances`, `correlations`, `variances`, `coef`, `stderror` (second-stage QML sandwich; empty for CCC), `predict` (`== H`), `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `islinear` (`false`), `forecast`, `plot_result` |
| `MGARCHForecast{T}` | `covariance` (``n \times n \times h``), `horizon`, `kind`, `n` | `report`, `point_forecast`, `point_estimate`, `has_uncertainty` (`false`) |

## Methods & Formulas

### Two-Step QMLE, Logit-Simplex Constraints & Sandwich Standard Errors

For CCC and DCC, Stage 1 fits independent univariate `GARCH(p, q)` models to each column of `Y` via `estimate_garch` and extracts standardized residuals ``z_t = D_t^{-1}\varepsilon_t``. For DCC, Stage 2 holds the margins fixed and maximizes the correlation quasi-log-likelihood ``\ell_c(a, b) = -\frac{1}{2}\sum_{t=1}^{T}(\ln |R_t| + z_t' R_t^{-1} z_t)`` via two-pass Nelder–Mead over unconstrained coordinates ``\theta \in \mathbb{R}^2`` mapped to the stationarity simplex ``s = \sigma(\theta_1) = a + b \in (0, 1)``, ``\lambda = \sigma(\theta_2)``, ``a = s\lambda``, ``b = s(1 - \lambda)``. For BEKK, one-step Gaussian QMLE maximizes ``\ell = -\frac{1}{2}\sum_{t=1}^{T}(n\ln(2\pi) + \ln |H_t| + \varepsilon_t' H_t^{-1} \varepsilon_t)`` directly using the same logit-simplex map for scalar BEKK and per-series ``a_i = \sqrt{s_i \lambda_i}, b_i = \sqrt{s_i(1 - \lambda_i)}`` guaranteeing ``a_i^2 + b_i^2 < 1`` for diagonal BEKK.

Second-stage standard errors (`stderror(m)`) evaluate the Bollerslev–Wooldridge QML sandwich ``\hat{V} = \hat{H}^{-1}(\hat{S}'\hat{S})\hat{H}^{-1}`` using the numerical observed-information Hessian ``\hat{H}`` and exact `ForwardDiff` per-observation score matrix ``\hat{S}`` in natural parameter space. Margin standard errors remain accessible via `stderror(m.margins[i])`.

### Error Conditions & Diagnostics

- `ArgumentError`: raised when `Y` has fewer than 2 series (`n < 2`), fewer than 2 observations (`T < 2`), contains `NaN`/`Inf`, or receives invalid `correction`, `kind`, `max_iter < 1`, or forecast horizon `h < 1`.
- Non-convergence warnings: emitted if the second-stage optimizer (or any margin fit) fails to certify convergence; inspect `m.converged` and increase `max_iter` on noisy or near-integrated correlation processes.

## References

- [aielli2013](@cite)
- [bollerslev1986](@cite)
- [bollerslev1990](@cite)
- [engle2002dcc](@cite)
- [engle_kroner1995](@cite)

**See also:** [Univariate Volatility & Stochastic Volatility](@ref volatility), [VAR & Bayesian VAR Models](@ref var_bvar), [Simulation & DGPs](@ref simulation_dgp), [Forecast Evaluation & Combination](@ref forecast_evaluation), [Visualization & Plotting](@ref visualization), [API Reference](@ref api_page).

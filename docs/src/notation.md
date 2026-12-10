# [Notation](@id notation)

This page collects the mathematical notation used throughout the documentation. Symbols are consistent across every page: a symbol defined here carries the same meaning everywhere it appears. Individual pages may introduce additional model-specific symbols, which they define locally on first use.

## Core Symbols

| Symbol | Description |
|---|---|
| ``y_t`` | ``n \times 1`` vector of endogenous variables at time ``t`` |
| ``Y`` | ``T \times n`` data matrix |
| ``x_t`` | ``n_x \times 1`` vector of state variables at time ``t`` |
| ``p`` | Number of lags in VAR |
| ``A_i`` | ``n \times n`` coefficient matrix for lag ``i`` |
| ``\Sigma`` | ``n \times n`` reduced-form error covariance |
| ``B_0`` | ``n \times n`` contemporaneous impact matrix |
| ``\varepsilon_t`` | ``n \times 1`` structural shocks |
| ``u_t`` | ``n \times 1`` reduced-form residuals |
| ``\Theta_h`` | ``n \times n`` impulse response matrix at horizon ``h`` |
| ``h`` | Forecast or impulse response horizon |
| ``H`` | Maximum horizon |

## Dimensions

| Symbol | Description |
|---|---|
| ``T`` | Sample size or number of time periods |
| ``n`` | Number of endogenous variables |
| ``N`` | Number of cross-sectional units (panel groups or large-``N`` observables) |
| ``n_x`` | Number of state variables |
| ``n_y`` | Number of control variables |

## Identification Symbols

| Symbol | Description |
|---|---|
| ``Q`` | ``n \times n`` orthogonal rotation matrix, ``Q'Q = I`` |
| ``P`` | Cholesky factor of ``\Sigma``, so that ``B_0 = P Q`` |

Every orthogonal identification scheme reduces to selecting ``Q`` under a different restriction set; the identification step never alters downstream IRF, FEVD, or historical decomposition calls. See [Zero-Restriction SVAR](@ref svar_zero_restrictions) and [Sign-Restricted SVAR](@ref svar_sign_restrictions).

## Structural Equilibrium Symbols

| Symbol | Description |
|---|---|
| ``\theta`` | Deep structural parameters |
| ``\phi`` | Tempering parameter (Sequential Monte Carlo) |
| ``\sigma`` | Perturbation scaling parameter |
| ``\Gamma_0, \Gamma_1`` | Coefficient matrices on ``y_t`` and ``y_{t-1}`` in the linear rational-expectations canonical form |
| ``\Psi, \Pi`` | Shock loading matrix and expectation-error selection matrix of the canonical form |
| ``G_1`` | ``n \times n`` state transition matrix of the solved linear system |
| ``z_t`` | Higher-order perturbation stacked endogenous vector (order ``\geq 2`` solutions) |
| ``\mathbb{E}_t[\cdot]`` | Rational-expectations operator (written `𝔼[x[t+1]]`, `𝔼[x[t] \| t - k]`, or `𝔼[x[t+1] \| :channel]` inside `@model`/`@block`/`@agent`) |
| ``\perp`` | Mixed-complementarity slackness operator (``a \ge 0 \perp b \ge 0``, written `⟂` inside `@constraints`) |

The symbol ``z_t`` denotes the stacked endogenous vector of a higher-order pruned perturbation solution (see [Higher-Order Pruned Perturbation](@ref higher_order_perturbation)). It is scoped to that context and never overlaps ``y_t``.

!!! note "Continuous-time convention"
    In [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha) the symbol ``z`` locally denotes the idiosyncratic labor-productivity state of the heterogeneous-agent problem rather than the perturbation stacked vector. Continuous-time pages define ``z`` locally; the two meanings do not interact.

## Input-Output Network Symbols

| Symbol | Description |
|---|---|
| ``Z`` | ``N \times N`` intermediate transaction flow matrix (column-oriented in `IOData`) |
| ``A`` | ``N \times N`` Leontief technical-coefficients matrix, ``A_{ij} = Z_{ij} / x_j`` |
| ``L`` | ``N \times N`` Leontief inverse (total-requirements matrix), ``L = (I - A)^{-1}`` |
| ``B, G`` | ``N \times N`` Ghosh allocation-coefficients matrix and Ghosh inverse ``G = (I - B)^{-1}`` |
| ``\lambda_i`` | Domar weight (gross sales of producer ``i`` divided by aggregate GDP) |
| ``\mu_i`` | Markup or wedge factor in Baqaee–Farhi distorted production networks |

## Interval Coverage Defaults

Default interval coverage follows domain conventions uniformly across estimators, `StatsAPI.confint`, `Tables.jl` extraction, `report`, and `plot_result`:

| Domain | Default Coverage | Default Quantiles | Constant |
|---|---|---|---|
| Macroeconometrics, time series, dynamic, structural, Bayesian, and LP-DiD (`estimate_did_lp`) | **68%** (`0.68`) | `[0.16, 0.5, 0.84]` | `DEFAULT_CI_MACRO` / `DEFAULT_QUANTILES_MACRO` |
| Microeconometrics, cross-sectional, discrete-choice, count, quantile, micro-panel, RDD, SUR/3SLS, GMM/SMM, cross-sectional `estimate_threshold`, and non-LP DiD (`estimate_did`, `estimate_did_event_study`, `sensitivity_honest_did`) | **90%** (`0.90`) | `[0.05, 0.5, 0.95]` | `DEFAULT_CI_MICRO` / `DEFAULT_QUANTILES_MICRO` |

- Query the domain default for any model or result with [`default_ci_level`](@ref)`(m)`, and extract a coefficient `DataFrame` at any coverage with [`coef_table`](@ref)`(m; conf_level=0.95)`.
- Every estimator, `confint`, `report`, and `plot_result` method accepts any coverage in ``(0, 1)`` via `conf_level` (or `level` on `StatsAPI.confint`/`coeftable`, and `quantiles` on Bayesian and fan outputs).
- Hypothesis-test significance thresholds (``\alpha = 0.05``) and Growth-at-Risk or Expected Shortfall tail probabilities remain explicit parameters.

## Operators

- ``\cdot`` — matrix-vector product
- ``\otimes`` — Kronecker product
- ``\text{tr}(\cdot)`` — trace
- ``X'`` — transpose of ``X``
- ``\hat{\theta}`` — sample estimate of ``\theta``

See [Bibliography](@ref bibliography) for the complete reference list backing the methods documented across the manual.

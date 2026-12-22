# [Nonlinear ARDL Models](@id nardl)

Nonlinear autoregressive distributed lag models (`estimate_nardl`) extend linear ARDL cointegration analysis to asymmetric long-run and short-run pass-through by decomposing forcing variables into cumulated positive and negative partial-sum processes. This page documents partial-sum NARDL estimation, enlarged-dimension bounds testing (`test_bounds`), long-run and short-run Wald symmetry tests (`test_symmetry`), and bootstrapped cumulative dynamic multipliers (`dynamic_multipliers`).

```@setup nardlgrp
using MacroEconometricModels, Random, Statistics

# US quarterly macro data (FRED-QD, pre-pandemic 1959Q1-2019Q4, 244 quarters)
qd_pre = load_example(:fred_qd)[1:244, :]

# Asymmetric Okun's law: unemployment rate vs 100 * log real GDP
y_unrate = qd_pre[:, "UNRATE"]
X_gdp = reshape(100.0 .* log.(qd_pre[:, "GDPC1"]), :, 1)

# Asymmetric crude-petroleum pass-through into CPI with real GDP control
y_cpi = 100.0 .* log.(qd_pre[:, "CPIAUCSL"])
X_pass = hcat(100.0 .* log.(qd_pre[:, "WPU0561"]),
              100.0 .* log.(qd_pre[:, "GDPC1"]))
```

## Syntax

```julia
# Nonlinear ARDL splitting all or selected columns into (x+, x-) partial sums
nm = estimate_nardl(y, X; asymmetric=:all, p=:auto, q=:auto, max_p=4, max_q=4,
                    ic=:aic, case=3, xnames=nothing, yname="y")

# Long-run and short-run Wald symmetry tests, bounds test, and dynamic multipliers
lr = long_run(nm)
bt = test_bounds(nm)
st = test_symmetry(nm)
dm = dynamic_multipliers(nm, H; bootstrap=true, n_boot=500,
                         conf_level=DEFAULT_CI_MACRO, seed=nothing,
                         rng=Random.default_rng())
```

## Quick Start

Estimate an asymmetric Okun's law NARDL linking the US unemployment rate (`UNRATE`) to cumulated expansions and contractions of `100 × log(GDPC1)` (`:fred_qd` [mccracken_ng2020](@cite), pre-pandemic 1959Q1–2019Q4 so pandemic lockdown outliers do not distort lag dynamics):

```@example nardlgrp
nm_okun = estimate_nardl(y_unrate, X_gdp; p=2, q=2,
                         yname="UNRATE", xnames=["log_gdp"])
report(nm_okun)
```

Compute cumulative dynamic multipliers over twelve quarters with recursive-design residual bootstrap confidence bands:

```@example nardlgrp
dm_okun = dynamic_multipliers(nm_okun, 12; bootstrap=true, n_boot=100, rng=Xoshiro(51))
report(dm_okun)
```

## Model Specification

[shin_yu_greenwood_nimmo2014](@citet) decompose each asymmetric forcing variable ``x_{j,t}`` around its initial value into cumulated positive and negative partial-sum level processes:

```math
x_{j,t}^+ = \sum_{s=2}^{t} \max(\Delta x_{j,s}, 0), \qquad x_{j,t}^- = \sum_{s=2}^{t} \min(\Delta x_{j,s}, 0), \qquad x_{j,t} = x_{j,1} + x_{j,t}^+ + x_{j,t}^-
```

where:
- ``x_{j,1}^+ = x_{j,1}^- = 0`` by normalization
- ``x_{j,t}^+`` and ``x_{j,t}^-`` are cumulated levels (inheriting the ``I(1)`` order of ``x_{j,t}``) replacing column ``j`` inside an enlarged levels ARDL equation

Substituting the partial-sum pairs into the conditional error-correction ARDL representation yields:

```math
\Delta y_t = c + \delta t + \alpha \Bigl(y_{t-1} - \sum_{j \in \mathcal{A}} \bigl(\theta_j^+ x_{j,t-1}^+ + \theta_j^- x_{j,t-1}^-\bigr) - \sum_{j \notin \mathcal{A}} \theta_j x_{j,t-1}\Bigr) + \sum_{i=1}^{p-1} \psi_i \Delta y_{t-i} + \sum_{j \in \mathcal{A}} \sum_{\ell=0}^{q_j - 1} \bigl(\pi_{j\ell}^+ \Delta x_{j,t-\ell}^+ + \pi_{j\ell}^- \Delta x_{j,t-\ell}^-\bigr) + u_t
```

where:
- ``\mathcal{A}`` is the index set of columns specified by `asymmetric` (`:all` or an explicit vector of column indices)
- ``\theta_j^+ = (\sum_\ell \beta_{j\ell}^+) / (1 - \sum_i \varphi_i)`` and ``\theta_j^- = (\sum_\ell \beta_{j\ell}^-) / (1 - \sum_i \varphi_i)`` are the positive and negative long-run pass-through multipliers
- ``\alpha = \sum_{i=1}^{p} \varphi_i - 1 < 0`` is the error-correction adjustment speed
- Each asymmetric regressor contributes **two** columns to the bounds-table dimension ``k`` in `test_bounds(nm)` [pesaran_shin_smith2001](@cite)

## Empirical Usage

### Selective Partial-Sum Pass-Through

Passing a vector of column indices to `asymmetric` splits only the chosen forcing variables while keeping control regressors symmetric. Here column `1` (`log_oil`, domestic crude petroleum PPI `WPU0561`) is split into `log_oil_POS` and `log_oil_NEG` in the equation for `log_cpi` (`CPIAUCSL`), while column `2` (`log_gdp`, real GDP `GDPC1`) enters symmetrically as an aggregate-demand control:

```@example nardlgrp
nm_oil = estimate_nardl(y_cpi, X_pass; asymmetric=[1], p=2, q=2,
                        yname="log_cpi", xnames=["log_oil", "log_gdp"])
report(nm_oil)
```

### Symmetry Testing

`test_symmetry` evaluates two Wald restrictions per asymmetric regressor: long-run equality ``H_0^{\text{LR}}: \theta_j^+ = \theta_j^-`` (via the delta method accounting for the shared denominator ``1 - \sum_i \varphi_i``) and short-run additive equality ``H_0^{\text{SR}}: \sum_\ell \pi_{j\ell}^+ = \sum_\ell \pi_{j\ell}^-``:

```@example nardlgrp
st_oil = test_symmetry(nm_oil)
report(st_oil)
```

Inspecting both rows separates persistent long-run pass-through asymmetry from transitory short-run price-adjustment asymmetry in US crude-petroleum transmission into headline consumer prices.

### Enlarged Bounds Testing

`test_bounds(nm_oil)` returns the Pesaran–Shin–Smith bounds test indexed at the enlarged regressor count ``k = 3`` (`log_oil_POS`, `log_oil_NEG`, `log_gdp`). Checking both the joint ``F``-statistic and the lagged-level ``t``-statistic guards against degenerate cointegration [pesaran_shin_smith2001](@cite), [shin_yu_greenwood_nimmo2014](@cite):

```@example nardlgrp
bt_oil = test_bounds(nm_oil)
report(bt_oil)
```

As the horizon grows in `dynamic_multipliers(nm_oil, 12; ...)`, the cumulative responses ``m_h^+`` and ``m_h^-`` trace the pass-through path from impact (``h = 0``) to the distinct long-run equilibria ``\hat{\theta}^+`` and ``\hat{\theta}^-``, while the asymmetry gap ``m_h^+ - m_h^-`` and its bootstrap confidence band quantify dynamic divergence across horizons:

```@example nardlgrp
dm_oil = dynamic_multipliers(nm_oil, 12; bootstrap=true, n_boot=100, rng=Xoshiro(52))
report(dm_oil)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `asymmetric` | `Union{Symbol,AbstractVector{<:Integer}}` | `:all` | `:all` splits every column of `X`; an index vector splits only the specified columns |
| `p` | `Union{Symbol,Integer}` | `:auto` | Autoregressive lag order (``p \ge 1``) or `:auto` for common-sample IC selection |
| `q` | `Union{Symbol,Integer,AbstractVector}` | `:auto` | Distributed-lag order(s) on the enlarged design (`:auto`, scalar `Int`, or length-``k`` vector) |
| `max_p` | `Int` | `4` | Grid upper bound for `p` when `p=:auto` |
| `max_q` | `Int` | `4` | Grid upper bound for each enlarged regressor lag when `q=:auto` |
| `ic` | `Symbol` | `:aic` | Lag selection criterion forwarded to `estimate_ardl`: `:aic` or `:bic` |
| `case` | `Int` | `3` | Pesaran–Shin–Smith deterministic case ``\in \{1, 2, 3, 4, 5\}`` |
| `xnames` | `Union{Nothing,Vector{String}}` | `nothing` | Original regressor labels (enlarged names append `"_POS"` and `"_NEG"`) |
| `yname` | `AbstractString` | `"y"` | Dependent-variable label |
| `bootstrap` | `Bool` | `true` | Compute recursive-design residual bootstrap bands in `dynamic_multipliers` |
| `n_boot` | `Int` | `500` | Bootstrap replications in `dynamic_multipliers` |
| `conf_level` | `Real` | `DEFAULT_CI_MACRO` | Coverage probability (`0.68`) for dynamic-multiplier bootstrap bands |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed recorded in `manifest` for reproducible multiplier bands |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for bootstrap multiplier bands |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `NARDLModel{T}` | `ardl`, `bounds`, `y`, `X`, `Xsplit`, `asym`, `meta`, `k_orig`, `k`, `xnames`, `enames`, `yname` | `report`, `coef`, `vcov`, `residuals`, `confint`, `nobs`, `dof`, `loglikelihood`, `aic`, `bic`, `long_run`, `test_bounds`, `test_symmetry`, `dynamic_multipliers`, `plot_result` |
| `NARDLSymmetryTest{T}` | `reg_index`, `reg_names`, `lr_stat`, `lr_p_chi2`, `lr_p_f`, `sr_stat`, `sr_p_chi2`, `sr_p_f`, `theta_pos`, `theta_neg`, `df`, `dof_resid` | `report`, `plot_result` |
| `NARDLMultipliers{T}` | `horizons`, `reg_index`, `reg_names`, `m_pos`, `m_neg`, `m_diff`, `m_pos_lo`, `m_pos_hi`, `m_neg_lo`, `m_neg_hi`, `m_diff_lo`, `m_diff_hi`, `theta_pos`, `theta_neg`, `nreps`, `level`, `manifest` | `report`, `plot_result`, `reproduce` |

## Methodology

### Dynamic Multiplier Recursion

Given the levels ARDL coefficients ``(\hat{\varphi}_1, \dots, \hat{\varphi}_p)`` and partial-sum distributed lags ``\hat{\beta}_0^\pm, \dots, \hat{\beta}_{q^\pm}^\pm``, `dynamic_multipliers` computes the cumulative response ``m_{j,h}^\pm`` to a unit permanent step in ``x_j^\pm`` recursively for ``h = 0, \dots, H`` [shin_yu_greenwood_nimmo2014](@cite):

```math
m_{j,h}^\pm = \sum_{i=1}^{\min(p, h)} \hat{\varphi}_i\, m_{j,h-i}^\pm + \sum_{\ell=0}^{\min(q_j^\pm, h)} \hat{\beta}_{j\ell}^\pm, \qquad \lim_{h \to \infty} m_{j,h}^\pm = \hat{\theta}_j^\pm
```

where:
- ``m_{j,0}^\pm = \hat{\beta}_{j0}^\pm`` is the contemporaneous impact multiplier
- ``m_{j,h}^+ - m_{j,h}^-`` (`m_diff`) measures the dynamic asymmetry gap at horizon ``h``

When `bootstrap=true`, `_bootstrap_multipliers` runs a condition-on-``x`` recursive-design residual bootstrap: centered residuals ``\hat{u}_t - \bar{u}`` are resampled with replacement, synthetic paths ``y_t^*`` are generated recursively holding `Xsplit` and the selected lag orders `(p, q)` fixed, and `estimate_ardl` is refit on each draw to form pointwise percentile intervals. For short-run symmetry testing, the sum of differenced ECM lag coefficients satisfies ``\sum_{\ell=0}^{q-1} \pi_\ell = -\sum_{\ell=1}^{q} \ell \beta_\ell`` via the Beveridge–Nelson polynomial identity ``B(L) = B(1) + (1 - L)\tilde{B}(L)``, yielding an exact linear Wald statistic directly from the levels regression covariance matrix [pesaran_shin1999](@cite).

### Error Diagnostics

- `ArgumentError`: raised when `length(y)` differs from `size(X, 1)`, `xnames` length does not match `size(X, 2)`, `asymmetric` contains out-of-range indices or is empty (use `estimate_ardl` for purely symmetric models), the enlarged regressor count exceeds the bounds-table ceiling `k = 10`, or `H < 0` in `dynamic_multipliers`.
- Degenerate cointegration caution: always inspect both `bt.f_decision` and `bt.t_decision`; if the bounds ``F``-test rejects while the ``t``-test on ``y_{t-1}`` fails to reject (or vice versa), the level relationship may be degenerate.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Autoregressive Distributed Lag Models](@ref ardl), [Single-Equation Cointegrating Regression](@ref cointegrating_regression), [Pooled Mean Group Models](@ref pooled_mean_group), [Reproducibility Provenance](@ref reproducibility_provenance), [Univariate Time Series API](@ref api_timeseries).

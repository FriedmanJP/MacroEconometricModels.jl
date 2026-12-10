# [Truncated Regression Models](@id truncated_regression)

Estimates normal linear regression models when both outcomes and covariates are observed only for observations strictly inside a truncation window ``(L, U)``, correcting the downward attenuation bias of ordinary least squares via conditional maximum likelihood.

## Syntax

```julia
# Normal truncated regression (matrix or CrossSectionData)
m_tr = estimate_truncreg(y, X; lower=0.0, upper=Inf, varnames=nothing,
                         max_iter=1000, tol=1e-8, depvar="y")
m_tr = estimate_truncreg(cs, depvar, indepvars; intercept=true,
                         lower=0.0, upper=Inf, max_iter=1000, tol=1e-8)
```

## Quick Start

```@setup trunc_ex
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260511)
mroz = load_example(:mroz)
mroz_pos = keeprows(mroz, mroz[:, "hours"] .> 0.0)
mroz_tr = CrossSectionData(
    hcat(
        mroz_pos[:, "hours"] ./ 1000.0,
        (mroz_pos[:, "nwifeinc"] .- mean(mroz_pos[:, "nwifeinc"])) ./ 10.0,
        mroz_pos[:, "educ"] .- 12.0,
        (mroz_pos[:, "exper"] .- mean(mroz_pos[:, "exper"])) ./ 10.0,
        (mroz_pos[:, "age"] .- mean(mroz_pos[:, "age"])) ./ 10.0,
        mroz_pos[:, "kidslt6"],
    );
    varnames=["hours_k", "nwifeinc_10k", "educ_c", "exper_dec", "age_dec", "kidslt6"],
)
covs = [:nwifeinc_10k, :educ_c, :exper_dec, :age_dec, :kidslt6]
```

Estimate a left-truncated normal regression (`lower = 0.0`) on annual labor supply in thousands of hours (`hours_k = hours / 1000 > 0`) for the 428 working women in the Mroz [mroz1987](@cite) dataset, using centered decade/ten-thousand-dollar covariate scales for well-conditioned observed information:

```@example trunc_ex
m_tr = estimate_truncreg(mroz_tr, :hours_k, covs; lower=0.0)
report(m_tr)
```

Compare against naive OLS on the same positive-hours subsample to inspect truncation attenuation:

```@example trunc_ex
m_ols = estimate_reg(mroz_tr, :hours_k, covs; cov_type=:hc1)
report(m_ols)
```

## Model Specification

Unlike censored regression ([Censored Regression Models](@ref censored_regression)), where covariates ``x_i`` remain observed for boundary observations, sample truncation discards every observation with ``y_i^* \le L`` or ``y_i^* \ge U`` completely [hausman_wise1977](@cite), [wooldridge2010](@cite). Conditioning the normal density ``y_i^* \mid x_i \sim \mathcal{N}(x_i' \beta, \sigma^2)`` on the sampling event ``L < y_i^* < U`` yields the truncated log-likelihood:

```math
f(y_i \mid x_i, L < y_i^* < U) = \frac{\frac{1}{\sigma}\,\phi\!\left(\frac{y_i - x_i' \beta}{\sigma}\right)}{\Phi(b_i) - \Phi(a_i)}, \qquad
\ell(\beta, \sigma) = \sum_{i=1}^{n} \left[
-\ln\sigma + \ln\phi\!\left(\frac{y_i - x_i' \beta}{\sigma}\right) - \ln\!\bigl(\Phi(b_i) - \Phi(a_i)\bigr)
\right]
```

where:
- ``a_i = (L - x_i' \beta) / \sigma`` and ``b_i = (U - x_i' \beta) / \sigma`` are the standardized lower and upper truncation points (with ``\Phi(-\infty) = 0`` and ``\Phi(+\infty) = 1``),
- ``y_i`` must satisfy ``L < y_i < U`` strictly for every retained observation ``i = 1, \dots, n``,
- the conditional mean inside the truncated sample is nonlinear in ``x_i``: ``\mathbb{E}[y_i \mid x_i, L < y_i^* < U] = x_i' \beta + \sigma\,\frac{\phi(a_i) - \phi(b_i)}{\Phi(b_i) - \Phi(a_i)}``, causing OLS on the truncated sample to attenuate slope estimates toward zero.

## Empirical Usage

### Working-Women Hours Under Positive-Hours Truncation

When the econometrician observes only employed workers (`hours > 0`) in [mroz1987](@cite) and does not observe non-participants, [`estimate_truncreg`](@ref) accounts explicitly for the missing left tail of the latent labor-supply distribution. Relative to naive OLS on the same 428 working women, truncated normal MLE produces larger-magnitude structural slopes and a larger estimated latent dispersion ``\hat{\sigma}`` because truncation compresses both the conditional slope and the conditional variance of ``y_i \mid y_i > 0`` [greene2018](@cite).

### Quantifying OLS Truncation Attenuation

To isolate truncation bias directly against known structural parameters, draw ``N_{\text{pop}} = 800`` observations from ``y_i^* = 1.0 + 1.5 x_{i1} - 0.9 x_{i2} + 1.4 \varepsilon_i`` with ``\varepsilon_i \sim \mathcal{N}(0, 1)``, retain only the truncated subsample satisfying ``y_i^* > 0.0``, and contrast OLS against truncated normal MLE:

```@example trunc_ex
n_pop = 800
X_pop = hcat(ones(n_pop), randn(rng, n_pop, 2))
y_pop = X_pop * [1.0, 1.5, -0.9] .+ 1.4 .* randn(rng, n_pop)
keep_pos = y_pop .> 0.0
y_obs = y_pop[keep_pos]
X_obs = X_pop[keep_pos, :]

m_sim_ols = estimate_reg(y_obs, X_obs; cov_type=:hc1,
                         varnames=["const", "x1", "x2"], depvar="y_pos")
m_sim_tr  = estimate_truncreg(y_obs, X_obs; lower=0.0,
                              varnames=["const", "x1", "x2"], depvar="y_pos")
report(m_sim_ols)
report(m_sim_tr)
```

Naive OLS severely attenuates ``\hat{\beta}_1`` and ``\hat{\beta}_2`` toward zero, whereas [`estimate_truncreg`](@ref) recovers the true population parameters ``\beta = (1.0, 1.5, -0.9)`` and ``\sigma = 1.4`` accurately.

### Two-Sided Window Truncation

When survey sampling restricts outcomes to a bounded income or expenditure band ``L < y_i < U`` (such as income-eligible program participants in [hausman_wise1977](@cite)), supply both `lower` and `upper`:

```@example trunc_ex
keep_win = (y_pop .> 0.0) .& (y_pop .< 4.0)
m_win = estimate_truncreg(y_pop[keep_win], X_pop[keep_win, :];
                          lower=0.0, upper=4.0,
                          varnames=["const", "x1", "x2"], depvar="y_band")
report(m_win)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lower` | `Real` | `0.0` | Strict lower truncation bound ``L`` (`-Inf` disables left truncation). |
| `upper` | `Real` | `Inf` | Strict upper truncation bound ``U`` (`Inf` disables right truncation). |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS optimization iterations. |
| `tol` | `Real` | `1e-8` | Gradient convergence tolerance (`default_abstol(T)`). |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |

## Stored Results

| Field | Type | Description |
|---|---|---|
| `y`, `X` | `Vector{T}`, `Matrix{T}` | Retained outcome vector and regressor matrix. |
| `beta` | `Vector{T}` | Estimated structural slope vector on the latent population scale. |
| `sigma`, `sigma_se` | `T`, `T` | Estimated population error standard deviation ``\hat{\sigma}`` and its delta-method standard error. |
| `vcov_mat` | `Matrix{T}` | Inverse observed-information ``k \times k`` covariance matrix for `beta`. |
| `residuals`, `fitted` | `Vector{T}` | Raw residuals ``y - X\hat{\beta}`` and latent linear predictions ``X\hat{\beta}``. |
| `loglik`, `aic`, `bic` | `T` | Maximized truncated normal log-likelihood and information criteria. |
| `lower`, `upper` | `T`, `T` | Lower and upper truncation thresholds. |
| `n_truncated` | `Int` | Count of retained truncated-sample observations. |
| `dist`, `method` | `Symbol`, `Symbol` | Distribution (`:normal`) and estimation method (`:mle`). |
| `varnames`, `depvar` | `Vector{String}`, `String` | Regressor labels and dependent variable label. |
| `converged` | `Bool` | L-BFGS optimizer convergence flag. |

Supported `StatsAPI` and reporting accessors on `TruncRegModel{T}`: `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`.

## Methodology

### Tail-Stable Log-Likelihood Maximization

[`estimate_truncreg`](@ref) parameterizes the unconstrained vector ``\theta = (\beta, \log \sigma) \in \mathbb{R}^{k+1}``, warm-started from OLS on the retained sample, and minimizes the negative truncated log-likelihood by L-BFGS using exact `ForwardDiff` gradients [cameron_trivedi2005](@cite). To avoid catastrophic cancellation in ``\ln(\Phi(b_i) - \Phi(a_i))`` when both ``a_i`` and ``b_i`` lie deep in the same normal tail, the denominator is evaluated using log-space CDF differences via `logcdf` and `logccdf`:

```math
\ln\!\bigl(\Phi(b_i) - \Phi(a_i)\bigr) =
\begin{cases}
\ln\Phi(b_i) + \ln\!\bigl(1 - e^{\ln\Phi(a_i) - \ln\Phi(b_i)}\bigr), & b_i \le 0, \\
\ln\bar{\Phi}(a_i) + \ln\!\bigl(1 - e^{\ln\bar{\Phi}(b_i) - \ln\bar{\Phi}(a_i)}\bigr), & a_i \ge 0
\end{cases}
```

where:
- ``\bar{\Phi}(z) = 1 - \Phi(z) = \Phi(-z)`` is the upper-tail normal survival function,
- the observed Fisher information matrix ``H(\hat{\theta}) = -\nabla^2_\theta \ell(\hat{\theta})`` is computed via automatic differentiation at convergence and transformed to ``(\hat{\beta}, \hat{\sigma})`` with ``\operatorname{SE}(\hat{\sigma}) = \hat{\sigma} \sqrt{[H^{-1}]_{k+1,k+1}}``.

Truncated normal MLE relies more strongly on homoskedasticity and normality than OLS; when covariates for the excluded observations are also available, prefer [Censored Regression Models](@ref censored_regression) (for direct outcome censoring) or [Sample Selection Models](@ref sample_selection) (for incidental selection).

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= k`, `lower >= upper`, any observation violates strict interior membership ``L < y_i < U``, or `length(varnames) != k`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Censored Regression Models](@ref censored_regression), [Sample Selection Models](@ref sample_selection), [Least Squares Regression](@ref ols_wls), [Regression Econometrics API](@ref api_regression).

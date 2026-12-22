# [Truncated Regression Models](@id truncated_regression)

Estimates normal linear regression models when both outcomes and covariates are observed only for observations strictly inside a truncation window ``(L, U)``, correcting the downward attenuation bias of ordinary least squares via conditional maximum likelihood.

## Syntax

```julia
# Normal truncated regression (matrix or CrossSectionData)
m_tr = estimate_truncreg(y, X; lower=0.0, upper=Inf, cov_type=:mle,
                         clusters=nothing, varnames=nothing,
                         max_iter=1000, tol=default_abstol(T), depvar="y")
m_tr = estimate_truncreg(cs, depvar, indepvars; intercept=true,
                         lower=0.0, upper=Inf, cov_type=:mle,
                         clusters=nothing, max_iter=1000, tol=default_abstol(T))
```

## Quick Start

```@setup trunc_ex
using MacroEconometricModels, LinearAlgebra, Statistics
mroz = load_example(:mroz)
mroz_full = CrossSectionData(
    hcat(
        mroz[:, "hours"] ./ 1000.0,
        (mroz[:, "nwifeinc"] .- mean(mroz[:, "nwifeinc"])) ./ 10.0,
        mroz[:, "educ"] .- 12.0,
        (mroz[:, "exper"] .- mean(mroz[:, "exper"])) ./ 10.0,
        (mroz[:, "age"] .- mean(mroz[:, "age"])) ./ 10.0,
        mroz[:, "kidslt6"],
    );
    varnames=["hours_k", "nwifeinc_10k", "educ_c", "exper_dec", "age_dec", "kidslt6"],
)
mroz_tr = keeprows(mroz_full, mroz_full[:, "hours_k"] .> 0.0)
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

### Comparing Truncated MLE Against Full-Sample Tobit

When non-participants' covariates are available, Type-I Tobit ([Censored Regression Models](@ref censored_regression)) uses all `753` observations—combining intensive and extensive margins—whereas truncated MLE conditions purely on the `428` working women. Compare `estimate_tobit` on `mroz_full` against `m_tr` using identical centered covariate scales:

```@example trunc_ex
m_tb_full = estimate_tobit(mroz_full, :hours_k, covs; lower=0.0)
report(m_tb_full)
```

Tobit typically delivers tighter standard errors by incorporating the `325` censored zero-hour observations; agreement or divergence between `m_tr` and `m_tb_full` also provides an informal check on whether a single latent normal index governs both participation and hours worked.

### Two-Sided Window Truncation

When sampling restricts outcomes strictly to a bounded band ``L < y_i < U``—such as working women's log hourly wages lying strictly in ``(0.0, 2.5)`` (`397` of `428` employed women in [mroz1987](@cite), excluding `21` observations at or below `1` dollar per hour and `10` high-wage earners at or above ``e^{2.5} \approx 12.18`` dollars per hour; [hausman_wise1977](@cite))—supply both `lower` and `upper` and compare against OLS on the same subsample:

```@example trunc_ex
mroz_pos = keeprows(mroz, mroz[:, "hours"] .> 0.0)
mroz_wband = keeprows(mroz_pos, (mroz_pos[:, "lwage"] .> 0.0) .& (mroz_pos[:, "lwage"] .< 2.5))
w_covs = [:educ, :exper, :expersq, :city]
m_band_ols = estimate_reg(mroz_wband, :lwage, w_covs; cov_type=:hc1)
m_band_tr = estimate_truncreg(mroz_wband, :lwage, w_covs; lower=0.0, upper=2.5)
report(m_band_ols)
report(m_band_tr)
```

Because excluding both tails compresses the observed wage distribution relative to the unimodal latent normal density, OLS attenuates the Mincer wage-equation slopes toward zero relative to the two-sided truncated normal MLE estimates (and underestimates the latent wage dispersion ``\hat{\sigma}``).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lower` | `Real` | `0.0` | Strict lower truncation bound ``L`` (`-Inf` disables left truncation). |
| `upper` | `Real` | `Inf` | Strict upper truncation bound ``U`` (`Inf` disables right truncation). |
| `cov_type` | `Symbol` | `:mle` | Covariance estimator: `:mle`, `:ols`, `:hc0`, `:hc1`, or `:cluster`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `max_iter` | `Int` | `1000` | Maximum L-BFGS optimization iterations. |
| `tol` | `Real` | `default_abstol(T)` | Gradient convergence tolerance for L-BFGS optimization. |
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

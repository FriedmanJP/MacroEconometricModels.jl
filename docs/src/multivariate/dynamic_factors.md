# [Dynamic Factor Models](@id dynamic_factors)

Dynamic Factor Models extend static principal components by specifying an explicit vector autoregressive law of motion for the latent factors inside a linear Gaussian state-space system, enabling maximum-likelihood smoothing, dynamic forecasting, and high-dimensional structural shock identification [stock_watson2002](@cite), [forni_giannone_lippi_reichlin2009](@cite). In `MacroEconometricModels.jl`, [`estimate_dynamic_factors`](@ref) provides both two-step PCA-VAR and Kalman-smoother EM estimation, complemented by lag-rank selection ([`select_dynamic_factors`](@ref)), factor stability checks ([`companion_matrix_factors`](@ref), [`is_stationary`](@ref)), multi-step [`forecast`](@ref), and structural dynamic factor modeling ([`estimate_structural_dfm`](@ref)).

## Syntax

```julia
# State-space dynamic factor model (two-step PCA+VAR or Kalman-smoother EM)
dfm  = estimate_dynamic_factors(X, r, p;
                                method=:two_step, standardize=true,
                                max_iter=100, tol=1e-6, diagonal_idio=true)

# Joint (r, p) selection and factor-VAR stability diagnostics
sel  = select_dynamic_factors(X, max_r, max_p; standardize=true, method=:two_step)
C_f  = companion_matrix_factors(dfm)
stat = is_stationary(dfm)

# Multi-step factor and panel forecasting
fc   = forecast(dfm, h; ci_method=:theoretical, conf_level=0.68,
                n_boot=1000, rng=Random.default_rng(), seed=nothing)

# Structural Dynamic Factor Model (FGLR or FHLZ) and panel-wide IRFs
sdfm = estimate_structural_dfm(X, q;
                               identification=:cholesky, p=:auto, H=40, r=0,
                               method=:fglr, order=nothing, units=:raw,
                               store_all=false, max_draws=1000,
                               varnames=nothing, shock_names=nothing)
ir_s = irf(sdfm, horizon; space=:panel, ci_method=:none, n_boot=200, conf_level=0.68)
```

## Quick Start

Fit a two-step Dynamic Factor Model (`r = 2` factors, `p = 2` VAR lags) on the 12-series `FRED-MD` monthly macro panel (1999–2018):

```@example fac_dyn
using MacroEconometricModels

md = load_example(:fred_md)
panel_cols = [
    "INDPRO", "IPFINAL", "CUMFNS", "PAYEMS", "MANEMP", "UNRATE",
    "RPI", "HOUST", "CPIAUCSL", "PCEPI", "FEDFUNDS", "GS10",
]
md_sub = apply_tcode(md[481:720, panel_cols])
X_md = md_sub.data[3:end, :]

dfm_2s = estimate_dynamic_factors(X_md, 2, 2; method=:two_step)
report(dfm_2s)
```

Re-estimate the state-space factor model by full Kalman-smoother Expectation-Maximization (`method=:em`):

```@example fac_dyn
dfm_em = estimate_dynamic_factors(X_md, 2, 1; method=:em, max_iter=100, tol=1e-4)
report(dfm_em)
```

## Model Specification

A stationary ``T \times N`` macroeconomic panel ``X_t`` loads onto ``r`` latent factors ``F_t \in \mathbb{R}^r`` whose temporal evolution follows a covariance-stationary VAR(``p``) [stock_watson2002](@cite), [durbin_koopman2012](@cite):

```math
X_t = \Lambda F_t + e_t, \qquad
F_t = \sum_{\ell=1}^{p} A_\ell F_{t-\ell} + \eta_t, \qquad
e_t \sim \mathcal{N}(0, \Sigma_e), \qquad
\eta_t \sim \mathcal{N}(0, \Sigma_\eta)
```

where:
- ``\Lambda \in \mathbb{R}^{N \times r}`` is the factor loading matrix mapping common states to observables,
- ``A_1, \dots, A_p \in \mathbb{R}^{r \times r}`` govern factor transition dynamics with companion matrix ``C_F``, stationary whenever ``\max_k |\lambda_k(C_F)| < 1``,
- ``\Sigma_\eta \in \mathbb{R}^{r \times r}`` is the factor innovation covariance matrix,
- ``\Sigma_e \in \mathbb{R}^{N \times N}`` is the idiosyncratic error covariance matrix, constrained to diagonal when `diagonal_idio=true`.

In a Structural Dynamic Factor Model (`estimate_structural_dfm`) driven by ``q \le r`` pervasive structural shocks ``\varepsilon_t \in \mathbb{R}^q`` [forni_giannone_lippi_reichlin2009](@cite), the reduced-rank factor innovation satisfies ``\eta_t = K B_0 \varepsilon_t`` where ``K \in \mathbb{R}^{r \times q}`` spans the ``q`` leading eigenvectors of ``\Sigma_\eta`` and ``B_0 \in \mathbb{R}^{q \times q}`` is identified via recursive Cholesky, long-run, sign, narrative, proxy, or statistical restrictions.

## Empirical Usage

### State-Space Factor Forecasting

Two-step estimation (`method=:two_step`) extracts static PCA factors ``\hat{F}_t`` ([bai_ng2002](@cite)) and fits a VAR(``p``) to ``\hat{F}_t`` in closed form. Maximum-likelihood EM (`method=:em`) initializes from the two-step fit and alternates Kalman smoothing (E-step) with closed-form updates of ``(\Lambda, A, \Sigma_\eta, \Sigma_e)`` (M-step), extracting smoother latent factors when idiosyncratic noise is heterogeneous across series [durbin_koopman2012](@cite).

```@example fac_dyn
fc_dfm = forecast(dfm_em, 6; ci_method=:theoretical, conf_level=0.68)
report(fc_dfm)
```

### Structural Dynamic Factor Identification

Passing the panel to [`estimate_structural_dfm`](@ref) implements either the static-factor reduction of [forni_giannone_lippi_reichlin2009](@citet) (`method=:fglr`) or the singular block-VAR representation of [forni_hallin_lippi_zaffaroni2015](@citet) (`method=:fhlz`). Generic [`irf`](@ref) maps structural shocks directly to all ``N`` panel series (`space=:panel`) in either original units (`units=:raw`) or standardized units (`units=:standardized`).

```@example fac_dyn
sdfm = estimate_structural_dfm(X_md, 2; r=2, p=2, H=12,
                               identification=:cholesky,
                               varnames=panel_cols,
                               shock_names=["real", "nominal"])
report(sdfm)

ir_panel = irf(sdfm, 12; space=:panel)
fig_irf = plot_result(sdfm; view=:irf, ncols=4)
fig_panel_irf = plot_result(ir_panel; shock=1, ncols=4)
fig_impact = plot_result(sdfm; view=:impact)
report(ir_panel)
```

![Structural Dynamic Factor Model structural impulse responses](../assets/plots/sdfm_irf.svg)
![Structural Dynamic Factor Model structural impulse responses (dark)](../assets/plots/sdfm_irf_dark.svg)

![Structural Dynamic Factor Model panel-wide impulse responses](../assets/plots/sdfm_panel_irf.svg)
![Structural Dynamic Factor Model panel-wide impulse responses (dark)](../assets/plots/sdfm_panel_irf_dark.svg)

![Structural Dynamic Factor Model impact response distribution across panel series](../assets/plots/sdfm_impact.svg)
![Structural Dynamic Factor Model impact response distribution across panel series (dark)](../assets/plots/sdfm_impact_dark.svg)

On the `FRED-MD` panel [mccracken_ng2016](@cite), a real activity innovation raises industrial production, capacity utilization, and payroll employment synchronously while lowering unemployment, whereas a nominal innovation primarily shifts consumer price inflation and short-term interest rates.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:two_step` | DFM estimator (`:two_step` or `:em`); in `estimate_structural_dfm`, structural representation (`:fglr` or `:fhlz`). |
| `standardize` | `Bool` | `true` | Standardize columns of `X` to zero mean and unit variance prior to estimation. |
| `max_iter` | `Int` | `100` | Maximum EM iterations when `method === :em`. |
| `tol` | `Float64` | `1e-6` | Relative log-likelihood convergence threshold for EM estimation. |
| `diagonal_idio` | `Bool` | `true` | Restrict idiosyncratic covariance ``\Sigma_e`` to diagonal. |
| `ci_method` | `Symbol` | `:theoretical` | Forecast interval method in `forecast(::DynamicFactorModel, h)` (`:none`, `:theoretical`, `:bootstrap`). |
| `conf_level` | `Real` | `0.68` | Nominal uncertainty band coverage (`DEFAULT_CI_MACRO`). |
| `n_boot` | `Int` | `1000` | Bootstrap replications in `forecast` (`200` in `irf(::StructuralDFM)`). |
| `identification` | `Symbol` | `:cholesky` | Structural identification rule in `estimate_structural_dfm` (`:cholesky`, `:sign`, `:long_run`, `:proxy`, `:arias`, `:uhlig`, or statistical ID). |
| `p` | `Union{Int,Symbol}` | `:auto` | Factor VAR lag order in `estimate_structural_dfm` (`:auto` selects by BIC). |
| `H` | `Int` | `40` | Precomputed structural impulse response horizon stored on `StructuralDFM`. |
| `r` | `Int` | `0` | Static factor rank in `estimate_structural_dfm` (`0` selects automatically). |
| `units` | `Symbol` | `:raw` | Panel IRF scale in `estimate_structural_dfm` (`:raw` original units or `:standardized`). |
| `restriction_space` | `Symbol` | `:panel` | Space in which sign restrictions are evaluated (`:panel` or `:factor`). |
| `store_all` | `Bool` | `false` | Retain all accepted rotation draws in `identified_set` under set identification. |
| `max_draws` | `Int` | `1000` | Maximum orthogonal rotation draws for set-identified `StructuralDFM`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `DynamicFactorModel{T}` | `X`, `factors`, `loadings`, `A`, `factor_residuals`, `Sigma_eta`, `Sigma_e`, `eigenvalues`, `explained_variance`, `cumulative_variance`, `r`, `p`, `method`, `standardized`, `converged`, `iterations`, `loglik` | `report`, `forecast`, `companion_matrix_factors`, `is_stationary`, `predict`, `residuals`, `r2`, `aic`, `bic`, `loglikelihood`, `nobs`, `save_model` |
| `StructuralDFM{T}` | `gdfm`, `factor_var`, `B0`, `Q`, `identification`, `structural_irf`, `loadings_td`, `p_var`, `shock_names`, `varnames`, `K`, `r`, `method`, `static_factors`, `loadings_static`, `shock_variance_share`, `units`, `identified_set`, `max_eigenvalue_modulus`, `manifest` | `report`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `plot_result`, `confint`, `bai_ng_q`, `varindex`, `save_model` |

## Methodology

Under `method=:em`, the state vector stacks ``s_t = [F_t', F_{t-1}', \dots, F_{t-p+1}']' \in \mathbb{R}^{rp}``. Each E-step executes a forward Kalman filter and Rauch–Tung–Striebel backward smoother to obtain posterior state means ``\hat{s}_{t \mid T}``, contemporaneous covariances ``P_{t \mid T}``, and lag-one cross-covariances ``P_{t,t-1 \mid T}``. Each M-step updates ``\Lambda``, the companion transition blocks ``A_1, \dots, A_p``, ``\Sigma_\eta``, and ``\Sigma_e`` analytically from the smoothed sufficient statistics until ``|\ell^{(k)} - \ell^{(k-1)}| < \mathrm{tol} \cdot |\ell^{(k-1)}|`` [durbin_koopman2012](@cite).

Under `estimate_structural_dfm(..., method=:fglr)`, the ``q`` leading eigenpairs of the ``r \times r`` factor-VAR residual covariance ``\hat{\Sigma}_\eta`` supply the reduced-rank mapping ``K`` (`shock_variance_share` reports the fraction of factor-innovation trace explained by the ``q`` primitive shocks), after which panel structural moving-average matrices are formed as ``\Theta_h^{\text{panel}} = \Lambda \Phi_h K B_0`` [forni_giannone_lippi_reichlin2009](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `r < 1`, `p < 1`, `r > min(T, N)`, `q > r`, `method` is unrecognized, `X` contains `NaN` or `Inf`, or identification overrides (`method`, `check_func`) are passed post-estimation to `irf`/`fevd`/`historical_decomposition` on a `StructuralDFM` (identification belongs at `estimate_structural_dfm` time).
- Non-stationarity warning: emitted if the maximum modulus of `companion_matrix_factors(dfm)` reaches or exceeds `0.999`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Factor Models](@ref static_factors), [Generalized Dynamic Factor Models](@ref generalized_dfm), [Factor-Augmented VAR](@ref favar), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Forecast Error Variance Decomposition](@ref variance_decomposition), [Multivariate Time Series API](@ref api_multivariate).

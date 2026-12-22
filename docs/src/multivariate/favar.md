# [Factor-Augmented VAR](@id favar)

Factor-Augmented Vector Autoregressions (FAVARs) embed latent factors extracted from a broad macroeconomic information panel alongside observed policy or key indicators inside a joint VAR, eliminating omitted-variable puzzles (such as the price puzzle) while delivering impulse responses across every series in the panel [bernanke_boivin_eliasz2005](@cite). In `MacroEconometricModels.jl`, [`estimate_favar`](@ref) implements two-step PCA-purged and Bayesian Carter–Kohn Gibbs FAVARs, while [`estimate_qfavar`](@ref) extends the framework to tail-dependent Quantile FAVARs via two-step QFM-QVAR and Variational Bayes [korobilis_schroder2025](@cite).

## Syntax

```julia
# Two-step and Bayesian Gibbs FAVAR (pass key column indices or separate matrix Y_key)
favar  = estimate_favar(X, key_indices, r, p;
                        method=:two_step, panel_varnames=nothing,
                        slow_indices=nothing)
bfavar = estimate_favar(X, key_indices, r, p;
                        method=:bayesian, panel_varnames=nothing,
                        n_draws=5000, burnin=1000,
                        rng=Random.default_rng(), seed=nothing)

# Unified FAVAR post-estimation (space=:factor or :panel)
ir_p   = irf(favar, horizon; space=:panel, method=:cholesky)
fv_f   = fevd(favar, horizon; method=:cholesky)
hd_f   = historical_decomposition(favar, horizon; method=:cholesky)
fc_f   = forecast(favar, h; space=:factor)
var_m  = to_var(favar)

# Quantile FAVAR (two-step QFM+QVAR or Variational Bayes)
qf_2s  = estimate_qfavar(X, key_indices, r, p, [0.10, 0.50, 0.90];
                         method=:two_step, standardize=true, cov_type=:none, seed=nothing)
qf_vb  = estimate_qfavar(X, key_indices, r, p, [0.10, 0.50, 0.90];
                         method=:vb, vb_maxiter=100, vb_tol=1e-4, n_draws=200, seed=nothing)
qir    = irf(qf_vb, H; space=:panel, shock=nothing, shock_size=1.0,
             tau_profile=0.10, ci_method=:credible)
qfc    = forecast(qf_2s, h; space=:panel, rearrange=true)
```

## Quick Start

```@setup fac_favar
using MacroEconometricModels, LinearAlgebra, Random, Statistics

md = load_example(:fred_md)
panel_cols = [
    "INDPRO", "IPFINAL", "CUMFNS", "PAYEMS", "MANEMP", "UNRATE",
    "RPI", "HOUST", "CPIAUCSL", "PCEPI", "WPSFD49207", "FEDFUNDS",
]
md_sub = extract_balanced(apply_tcode(md[:, panel_cols])["1999-01" => "2018-12", :])
X_fav = to_matrix(md_sub)
key_idx = [length(panel_cols)]  # FEDFUNDS
```

Fit a two-step Bernanke–Boivin–Eliasz FAVAR(2) combining two purged latent macro factors with the federal funds rate (`FEDFUNDS`) on the 12-series `FRED-MD` panel (1999–2018):

```@example fac_favar
favar = estimate_favar(X_fav, key_idx, 2, 2;
                       method=:two_step, panel_varnames=panel_cols)
report(favar)
```

Compute panel-wide structural impulse responses to a Cholesky monetary policy shock across all 12 macroeconomic observables:

```@example fac_favar
ir_panel = irf(favar, 12; method=:cholesky, space=:panel)
report(ir_panel)
```

## Model Specification

Let ``X_t \in \mathbb{R}^{N}`` denote a large macroeconomic information panel and ``Y_{\text{key},t} \in \mathbb{R}^{n_{\text{key}}}`` collect observed policy instruments or target variables. Following [bernanke_boivin_eliasz2005](@citet), the FAVAR relates ``X_t`` to ``r`` purged latent factors ``\tilde{F}_t`` and observed key variables via an observation equation, while the augmented vector ``z_t = [\tilde{F}_t', Y_{\text{key},t}']'`` evolves as a VAR(``p``):

```math
X_t = \Lambda \tilde{F}_t + \Lambda_y Y_{\text{key},t} + e_t, \qquad
\begin{bmatrix} \tilde{F}_t \\ Y_{\text{key},t} \end{bmatrix}
= c + \sum_{\ell=1}^{p} \Phi_\ell \begin{bmatrix} \tilde{F}_{t-\ell} \\ Y_{\text{key},t-\ell} \end{bmatrix} + u_t
```

where:
- ``\tilde{F}_t \in \mathbb{R}^{r}`` are latent factors purged of contemporaneous variation in ``Y_{\text{key},t}`` so double-counting is eliminated,
- ``\Lambda \in \mathbb{R}^{N \times r}`` and ``\Lambda_y \in \mathbb{R}^{N \times n_{\text{key}}}`` propagate both indirect factor responses and direct policy channels into every panel series ``X_{it}``,
- ``\Phi_1, \dots, \Phi_p \in \mathbb{R}^{(r + n_{\text{key}}) \times (r + n_{\text{key}})}`` govern joint factor-policy transition dynamics with innovation covariance ``\Sigma = \mathbb{E}[u_t u_t']``.

The Quantile FAVAR of [korobilis_schroder2025](@citet) generalizes both equations across quantile levels ``\tau \in (0, 1)`` using quantile factors ``\tilde{F}_t(\tau)`` and a recursive structural Quantile VAR ([chavleishvili_manganelli2024](@cite)):

```math
X_t = c(\tau) + \Lambda(\tau)\, \tilde{F}_t(\tau) + \Lambda_y(\tau)\, Y_{\text{key},t} + e_t(\tau), \qquad
A_0(\tau)\, z_t = \alpha(\tau) + \sum_{\ell=1}^{p} A_\ell(\tau)\, z_{t-\ell} + u_t(\tau)
```

where:
- ``A_0(\tau)`` is unit lower-triangular so recursive structural quantile shocks map cleanly across the panel at any target quantile profile `tau_profile`,
- multi-step panel forecasts apply monotone quantile rearrangement [chernozhukov_fernandez_val_galichon2010](@cite) when `rearrange=true`.

## Empirical Usage

### Two-Step Panel Impulse Responses

In the two-step estimator (`method=:two_step`), initial principal components ``\hat{C}_t`` are extracted from `X_fav` [bai_ng2002](@cite), slow-moving factors ``\hat{F}_{\text{slow},t}`` are extracted from `slow_indices` (defaulting to all non-key panel columns), ``\hat{C}_t`` is regressed on ``[1, \hat{F}_{\text{slow},t}, Y_{\text{key},t}]`` to isolate purged factors ``\tilde{F}_t = \hat{C}_t - \hat{B}_y (Y_{\text{key},t} - \bar{Y}_{\text{key}})``, and ``\tilde{F}_t`` is stacked ahead of `Y_key` in the VAR so slow-moving factors respond to policy rate innovations with a one-period lag.

![Extracted latent factors in a Factor-Augmented VAR](../assets/plots/favar_factors.svg)
![Extracted latent factors in a Factor-Augmented VAR (dark)](../assets/plots/favar_factors_dark.svg)

![Panel-wide FAVAR structural impulse responses to a key-variable shock](../assets/plots/favar_panel_irf.svg)
![Panel-wide FAVAR structural impulse responses to a key-variable shock (dark)](../assets/plots/favar_panel_irf_dark.svg)

Calling `to_var(favar)` converts the core factor-policy block into a standard [`VARModel`](@ref) compatible with every SVAR identification routine, while `irf(favar, 12; space=:panel)` projects factor-block impulse responses through ``[\Lambda, \Lambda_y]`` across all ``N`` series in `FRED-MD` [mccracken_ng2016](@cite).

### Bayesian Single-Step Gibbs FAVAR

Passing `method=:bayesian` estimates factors, loadings, and VAR coefficients jointly in one step via a Carter–Kohn forward-filtering backward-sampling (FFBS) Gibbs sampler with BBE anchor normalization ``\Lambda_{1:r,:} = I_r`` and ``\Lambda_{y,1:r,:} = 0``, propagating factor-extraction uncertainty into posterior impulse responses:

```@example fac_favar
bfavar = estimate_favar(X_fav, key_idx, 2, 2;
                        method=:bayesian, panel_varnames=panel_cols,
                        n_draws=60, burnin=30, seed=33)
report(bfavar)
```

### Two-Step Quantile FAVAR

To capture asymmetric tail transmission across the 12-series `FRED-MD` panel, [`estimate_qfavar`](@ref) with `method=:two_step` combines quantile factor extraction, BBE purging of `FEDFUNDS`, and a recursive structural Quantile VAR [korobilis_schroder2025](@cite):

```@example fac_favar
qf_2s = estimate_qfavar(X_fav, key_idx, 1, 1, [0.10, 0.50, 0.90];
                        method=:two_step, panel_varnames=panel_cols,
                        key_names=["FEDFUNDS"], seed=44)
report(qf_2s)
```

### Variational Bayes Quantile FAVAR

Passing `method=:vb` estimates the joint Quantile FAVAR on `FRED-MD` by Asymmetric Laplace normal-exponential Coordinate Ascent Variational Inference with Minnesota–Horseshoe shrinkage, supporting variational credible bands on panel-wide quantile impulse responses:

```@example fac_favar
qf_vb = estimate_qfavar(X_fav, key_idx, 1, 1, [0.10, 0.50, 0.90];
                        method=:vb, panel_varnames=panel_cols,
                        key_names=["FEDFUNDS"], vb_maxiter=300, vb_tol=5e-3,
                        n_draws=40, seed=45)
report(qf_vb)
```

```@example fac_favar
qir_lo = irf(qf_vb, 6; space=:panel, shock=2, tau_profile=0.10,
             ci_method=:credible, seed=46)
report(qir_lo)
```

Setting `tau_profile=0.10` traces shock propagation through the left tail of the distribution with variational credible bands (`ci_method=:credible`), preserving exact unit-impact identity on observed key columns.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:two_step` | Estimator variant: `:two_step` or `:bayesian` in `estimate_favar`; `:two_step` or `:vb` in `estimate_qfavar`. |
| `panel_varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Labels for the ``N`` columns of the information panel `X`. |
| `slow_indices` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Optional column indices of slow-moving variables for BBE purging in two-step `estimate_favar` (`nothing` uses all non-key columns). |
| `key_names` | `Union{Nothing,Vector{String}}` | `nothing` | Labels for observed key series in `estimate_qfavar`. |
| `n_draws` | `Int` | `5000` | Retained Gibbs draws in Bayesian FAVAR (`200` variational draws in QFAVAR `:vb`). |
| `burnin` | `Int` | `1000` | Discarded Gibbs burn-in sweeps in `estimate_favar(..., method=:bayesian)`. |
| `standardize` | `Bool` | `true` | Standardize `X_panel` prior to quantile factor extraction in `estimate_qfavar`. |
| `cov_type` | `Symbol` | `:none` | Standard-error mode in `estimate_qfavar` (`:none`, `:asymptotic`, or `:bootstrap`). |
| `vb_maxiter` | `Int` | `100` | Maximum Coordinate Ascent Variational Inference iterations per quantile in `estimate_qfavar(..., method=:vb)`. |
| `vb_tol` | `Real` | `1e-4` | Convergence tolerance for CAVI updates in QFAVAR `:vb`. |
| `space` | `Symbol` | `:factor` | Post-estimation output space (`:factor` default on `FAVARModel`, `:panel` default on `QuantileFAVAR`). |
| `tau_profile` | `Union{Real,AbstractVector{<:Real}}` | `0.10` | Target quantile or horizon-specific quantile path in `irf(::QuantileFAVAR, H)`. |
| `baseline_tau` | `Real` | `0.50` | Reference baseline quantile path subtracted in quantile impulse responses. |
| `rearrange` | `Bool` | `true` | Apply monotone quantile sorting across `taus` in `forecast(::QuantileFAVAR, h)`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed recorded in `ReproManifest`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `FAVARModel{T}` | `Y`, `p`, `B`, `U`, `Sigma`, `varnames`, `X_panel`, `panel_varnames`, `Y_key_indices`, `n_factors`, `n_key`, `factors`, `loadings`, `Lambda_y`, `factor_model`, `aic`, `bic`, `loglik` | `report`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `to_var`, `plot_result`, `confint`, `nvars`, `nlags`, `nobs`, `effective_nobs` |
| `BayesianFAVARPosterior{T}` | `B_draws`, `Sigma_draws`, `factor_draws`, `loadings_draws`, `lambda_y_draws`, `X_panel`, `panel_varnames`, `Y_key_indices`, `n_factors`, `n_key`, `n`, `p`, `data`, `varnames`, `manifest` | `report`, `irf`, `fevd`, `historical_decomposition`, `plot_result`, `nvars`, `nlags` |
| `QuantileFAVAR{T}` / `VBQuantileFAVARPosterior{T}` | `qvar`, `factors_list` / `factors_mean`, `loadings_list` / `loadings_mean`, `lambda_y_list` / `lambda_y_mean`, `taus`, `Y_key_indices`, `A0_draws`, `B_draws`, `loadings_draws`, `vb_converged`, `vb_iterations`, `manifest` | `report`, `irf`, `forecast`, `nvars`, `nlags`, `nobs`, `effective_nobs` |

## Methodology

In both two-step and Bayesian FAVARs, purging ``Y_{\text{key},t}`` from the extracted factors ensures that panel mappings compute ``\mathrm{IRF}_{X,h} = \Lambda \cdot \mathrm{IRF}_{\tilde{F},h} + \Lambda_y \cdot \mathrm{IRF}_{Y_{\text{key}},h}``, preserving exact identity on columns listed in `Y_key_indices` while decomposing every non-key series into indirect factor transmission and direct policy exposure [bernanke_boivin_eliasz2005](@cite).

Under `estimate_favar(..., method=:bayesian)`, rotational indeterminacy is resolved by imposing the BBE upper-block identification ``\Lambda_{1:r,:} = I_r`` and ``\Lambda_{y,1:r,:} = 0`` on the first ``r`` non-key columns; placing ``r`` informative slow-moving real-activity series at the front of `X` guarantees a well-conditioned anchor block. Under `estimate_qfavar(..., method=:vb)`, the Asymmetric Laplace scale-mixture representation admits closed-form Gaussian variational factor, loading, and QVAR updates with adaptive Horseshoe shrinkage across lags [korobilis_schroder2025](@cite).

### Error Diagnostics

- `ArgumentError`: thrown when `r < 1`, `p < 1`, `key_indices` fall outside `1:size(X, 2)`, `r >= size(X, 2) - n_key`, `taus` fall outside `(0, 1)`, `X` contains `NaN` or `Inf`, or `method`/`space` is unrecognized.
- `DimensionMismatch`: thrown when `size(Y_key, 1) != size(X, 1)` or `panel_varnames` mismatches `size(X, 2)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Factor Models](@ref static_factors), [Dynamic Factor Models](@ref dynamic_factors), [Quantile Factor Models](@ref quantile_factors), [Quantile VAR](@ref quantile_var), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).

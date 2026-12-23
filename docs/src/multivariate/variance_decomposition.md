# [Forecast Error Variance Decomposition](@id variance_decomposition)

Forecast error variance decomposition quantifies the fraction of each variable's ``H``-step ahead forecast-error mean squared error attributable to each structural shock across horizons or frequency bands. In `MacroEconometricModels.jl`, [`fevd`](@ref) computes orthogonal structural decompositions for VARs, BVARs, VECMs, Structural Local Projections, and Structural Dynamic Factor Models in both time and frequency domains, while [`generalized_fevd`](@ref) provides the ordering-invariant Pesaran–Shin decomposition.

## Syntax

```julia
# Orthogonal structural FEVD (frequentist and Bayesian VAR)
fv   = fevd(model::VARModel, horizon;
            method=:cholesky, shock_names=nothing, max_draws=1000,
            rng=Random.default_rng(), seed=nothing)
fv_b = fevd(post::BVARPosterior, horizon;
            method=:cholesky, quantiles=[0.16, 0.5, 0.84],
            point_estimate=:mean, threaded=true, max_draws=1000,
            shock_names=nothing)

# Ordering-invariant generalized FEVD (Pesaran and Shin 1998)
gfv   = generalized_fevd(model::VARModel, horizon; normalize=false, shock_names=nothing)
gfv_b = generalized_fevd(post::BVARPosterior, horizon;
                         normalize=false, quantiles=[0.16, 0.5, 0.84],
                         point_estimate=:mean, shock_names=nothing,
                         max_draws=1000, threaded=true)

# Structural DFM time-domain and spectral band FEVD
fv_panel = fevd(sdfm::StructuralDFM, horizon;
                space=:panel, view=:time,
                include_idiosyncratic=false, idio_model=:white)
fv_spec  = fevd(sdfm::StructuralDFM;
                view=:spectral, band=(2π / 32, 2π / 6),
                include_idiosyncratic=false)
```

## Quick Start

Compute a Cholesky forecast error variance decomposition on the quarterly US monetary VAR(4):

```@example fevd_ex
using MacroEconometricModels, Random

rng = Xoshiro(202619)
mp = load_example(:mp_shocks)
Y_us = mp.data[37:192, 1:3]
var_names = ["ygap", "infl", "ffr"]
m_var = estimate_var(Y_us, 4; varnames=var_names)
fv_var = fevd(m_var, 12; method=:cholesky)
fig_fv = plot_result(fv_var)
report(fv_var)
```

Compute the corresponding Bayesian posterior FEVD with credible intervals:

```@example fevd_ex
post_bvar = estimate_bvar(Y_us, 4; n_draws=60, prior=:minnesota,
                          hyper=MinnesotaHyperparameters(; tau=2.0),
                          varnames=var_names, rng=rng)
fv_bvar = fevd(post_bvar, 12; method=:cholesky, quantiles=[0.16, 0.5, 0.84])
fig_bfv = plot_result(fv_bvar)
report(fv_bvar)
```

## Model Specification

Given structural moving-average responses ``\Theta_h = \Phi_h B_0`` from a covariance-stationary VAR(``p``) with orthonormal structural shocks ``\mathbb{E}[\varepsilon_t \varepsilon_t'] = I_n``, the ``H``-step forecast error is ``y_{t+H} - \mathbb{E}_t[y_{t+H}] = \sum_{h=0}^{H-1} \Theta_h \varepsilon_{t+H-h}``. The orthogonal forecast error variance share of variable ``i`` attributable to shock ``j`` at horizon ``H`` is [sims1980](@cite), [lutkepohl2005](@cite):

```math
\mathrm{FEVD}_{ij}(H) = \frac{\sum_{h=0}^{H-1} \Theta_{h,ij}^2}{\sum_{h=0}^{H-1} \sum_{k=1}^{n} \Theta_{h,ik}^2}
```

where:
- ``\Theta_{h,ij}`` is the ``(i, j)`` element of the ``h``-step structural moving-average matrix ``\Theta_h = \Phi_h B_0``,
- the numerator accumulates the mean squared forecast error of variable ``i`` induced by shock ``j`` over horizons ``0, \dots, H - 1``,
- the denominator equals the total ``H``-step forecast-error variance ``\bigl[\sum_{h=0}^{H-1} \Phi_h \Sigma \Phi_h'\bigr]_{ii}``, guaranteeing ``\sum_{j=1}^{n} \mathrm{FEVD}_{ij}(H) = 1`` whenever ``B_0 B_0' = \Sigma``.

When variable ordering is uncertain or reduced-form innovations are correlated without an orthogonal rotation, [pesaran_shin1998](@citet) define the ordering-invariant generalized variance decomposition:

```math
\mathrm{gFEVD}_{ij}(H) = \frac{\sigma_{jj}^{-1} \sum_{h=0}^{H-1} \bigl(e_i' \Phi_h \Sigma e_j\bigr)^2}{\sum_{h=0}^{H-1} e_i' \Phi_h \Sigma \Phi_h' e_i}
```

where:
- ``\sigma_{jj} = \Sigma_{jj}`` is the reduced-form residual variance of equation ``j``,
- ``e_i`` and ``e_j`` are standard basis vectors in ``\mathbb{R}^n``,
- raw generalized shares generally sum above one when ``\Sigma`` is non-diagonal; setting `normalize=true` divides each row by its row sum so shares sum to unity.

For high-dimensional panels modeled by a [`StructuralDFM`](@ref) [forni_giannone_lippi_reichlin2009](@cite), the frequency-domain variance decomposition integrates squared structural transfer magnitudes over a frequency band ``[\omega_1, \omega_2] \subseteq [0, \pi]``:

```math
S_{ij}^{[\omega_1, \omega_2]} = \frac{1}{\pi} \int_{\omega_1}^{\omega_2} \bigl|\Theta_{ij}(\omega)\bigr|^2 \, d\omega, \qquad
\mathrm{sFEVD}_{ij}^{[\omega_1, \omega_2]} = \frac{S_{ij}^{[\omega_1, \omega_2]}}{\sum_{k=1}^{q} S_{ik}^{[\omega_1, \omega_2]} + S_{i,\text{idio}}^{[\omega_1, \omega_2]}}
```

where:
- ``\Theta(\omega) = \Lambda \bigl(I_r - \sum_{\ell=1}^{p} A_\ell e^{-i\ell\omega}\bigr)^{-1} B_0`` (under `:fglr`) or ``\sum_{h=0}^{H-1} C_h e^{-ih\omega}`` (under `:fhlz`) is the ``N \times q`` complex panel transfer function,
- ``[\omega_1, \omega_2]`` spans the target business-cycle or trend frequency band in radians per period,
- ``S_{i,\text{idio}}^{[\omega_1, \omega_2]}`` is the Bartlett-smoothed idiosyncratic spectral power integrated over ``[\omega_1, \omega_2]`` (included when `include_idiosyncratic=true`).

## Empirical Usage

### Orthogonal Cholesky Decomposition

In the quarterly US monetary VAR, impact variance (`h = 1`) reflects the recursive ordering directly, whereas medium- and long-horizon shares (`h = 8, 12`) capture feedback through the lag polynomial.

![Frequentist forecast error variance decomposition across horizons](../assets/plots/fevd_freq.svg)
![Frequentist forecast error variance decomposition across horizons (dark)](../assets/plots/fevd_freq_dark.svg)

### Ordering-Invariant Generalized FEVD

Because Cholesky FEVDs depend on variable ordering whenever reduced-form residuals correlate contemporaneously, comparing [`generalized_fevd`](@ref) against recursive Cholesky quantifies ordering sensitivity immediately.

```@example fevd_ex
gfv_norm = generalized_fevd(m_var, 12; normalize=true)
report(gfv_norm)
```

Normalized generalized variance shares stay invariant under any permutation of the columns of `Y_us`, making them useful for robustness checks and spillover tables across macro-financial variables.

### Bayesian Posterior Variance Shares

Evaluating the decomposition draw by draw over a [`BVARPosterior`](@ref) propagates estimation uncertainty into credible bands across every `(variable, shock, horizon)` cell.

![Bayesian forecast error variance decomposition with posterior uncertainty](../assets/plots/fevd_bayesian.svg)
![Bayesian forecast error variance decomposition with posterior uncertainty (dark)](../assets/plots/fevd_bayesian_dark.svg)

```@example fevd_ex
gfv_bvar = generalized_fevd(post_bvar, 12; normalize=true, point_estimate=:median)
report(gfv_bvar)
```

### Frequency-Domain Spectral FEVD

On the ten-series monthly `FRED-MD` panel (`INDPRO` through `GS10`), evaluating `fevd(m_sdfm; view=:spectral, band=(2π / 96, 2π / 18), include_idiosyncratic=true)` isolates each series' business-cycle variance (18 to 96 months) driven by common structural shocks versus idiosyncratic noise.

```@example fevd_ex
md = load_example(:fred_md)
panel_cols = ["INDPRO", "PAYEMS", "UNRATE", "RPI", "HOUST",
              "CPIAUCSL", "PCEPI", "FEDFUNDS", "GS1", "GS10"]
md_sub = apply_tcode(md[361:720, panel_cols])
X_panel = md_sub.data[3:end, :]
m_sdfm = estimate_structural_dfm(X_panel, 2; r=2, p=2, H=12,
                                 identification=:cholesky,
                                 varnames=panel_cols,
                                 shock_names=["real", "nominal"])
sfv = fevd(m_sdfm; view=:spectral, band=(2π / 96, 2π / 18), include_idiosyncratic=true)
fig_sdfm = plot_result(m_sdfm; view=:fevd, var=1)
report(sfv)
```

![Structural Dynamic Factor Model forecast error variance decomposition](../assets/plots/sdfm_fevd.svg)
![Structural Dynamic Factor Model forecast error variance decomposition (dark)](../assets/plots/sdfm_fevd_dark.svg)

Real activity series (`INDPRO`, `PAYEMS`, `UNRATE`) display substantial common-shock business-cycle variance shares, while individual price and long-rate series retain higher idiosyncratic shares.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:cholesky` | Structural identification rule for `fevd` (`:cholesky`, `:sign`, `:narrative`, `:long_run`, `:proxy`, `:ab`, `:max_share`, `:arias`, `:svec`). |
| `normalize` | `Bool` | `false` | Row-normalize Pesaran–Shin shares to unit sum in `generalized_fevd`. |
| `quantiles` | `Vector{<:Real}` | `[0.16, 0.5, 0.84]` | Posterior credible quantile levels for `BayesianFEVD` and set-identified FEVDs. |
| `point_estimate` | `Symbol` | `:mean` | Posterior summary statistic (`:mean` or `:median`) on `BVARPosterior`. |
| `threaded` | `Bool` | `true` | Parallelize posterior draw evaluation with thread-count-invariant `Xoshiro` seeds. |
| `max_draws` | `Int` | `1000` | Maximum orthogonal rotation draws for set-identified schemes. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Custom shock labels for reporting tables and plots. |
| `space` | `Symbol` | `:factor` | Output space on time-domain `fevd(::StructuralDFM, horizon)`: `:factor` or `:panel`. |
| `view` | `Symbol` | `:time` | Time-domain (`:time`) vs frequency-band (`:spectral`, default when `horizon` omitted) on `StructuralDFM`. |
| `band` | `Tuple{Real,Real}` | `(2π / 32, 2π / 6)` | Angular frequency interval ``(\omega_1, \omega_2) \subseteq [0, \pi]`` for spectral FEVD. |
| `include_idiosyncratic` | `Bool` | `false` | Append an `"Idiosyncratic"` variance-share column on `StructuralDFM`. |
| `idio_model` | `Symbol` | `:white` | Idiosyncratic error process (`:white` or `:ar1`) for time-domain `StructuralDFM` panel FEVD. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Deterministic integer seed for randomized rotation draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `FEVD{T}` | `decomposition` (`n×n×H`), `proportions` (`n×n×H`), `variables`, `shocks`, `n_effective` | `report`, `plot_result`, `point_estimate`, `has_uncertainty`, `long_table`, `save_model` |
| `BayesianFEVD{T}` | `quantiles` (`n×n×H×q`), `point_estimate` (`n×n×H`), `horizon`, `variables`, `shocks`, `quantile_levels`, `n_requested`, `n_effective`, `n_failed` | `report`, `plot_result`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `long_table`, `save_model` |
| `SpectralFEVDResult{T}` | `shares` (`N×n_s`), `power_band`, `total_power_band`, `band`, `include_idiosyncratic`, `varnames`, `shock_names` | `report`, `point_estimate`, `save_model` |

All time-domain FEVD objects (`FEVD`, `BayesianFEVD`, `LPFEVD`) share unified axis order `(variable, shock, horizon)` with `1`-based horizons `1:H` in `long_table`.

## Methodology

For set-identified models (`:sign`, `:narrative`, `:arias`), `fevd` computes the orthogonal variance share inside every accepted rotation draw first and then extracts (importance-weighted) pointwise quantiles across draws [fry_pagan2011](@cite). Evaluating the FEVD directly on the pointwise-median impulse response would violate ``\Sigma``-orthonormality because pointwise medians mix distinct structural models across horizons [kilian_lutkepohl2017](@cite).

Spectral band integration in `fevd(::StructuralDFM; view=:spectral)` evaluates ``|\Theta_{ij}(\omega)|^2`` at 64 Gauss–Legendre quadrature nodes mapped linearly onto ``[\omega_1, \omega_2]``. When `include_idiosyncratic=true`, idiosyncratic panel residuals are transformed with a Bartlett lag-window spectral estimator using automatic bandwidth ``\lfloor \sqrt{T} \rfloor`` before integrating over the identical quadrature grid.

### Error Diagnostics

- `ArgumentError`: thrown when `horizon < 1`, `band` fails ``0 \le \omega_1 < \omega_2 \le \pi``, `idio_model` is neither `:white` nor `:ar1`, `space` is not `:factor` or `:panel`, or `shock_names` mismatches the number of shocks.
- Non-orthonormality warning: if an impact matrix fails ``B_0 B_0' \approx \Sigma``, `fevd` emits a diagnostic warning directing the user to [`generalized_fevd`](@ref).
- `IdentificationError`: thrown when set-identification yields zero valid draws across the posterior.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Impulse Response Analysis](@ref impulse_responses), [Historical Shock Decomposition](@ref historical_decomposition), [Structural Local Projections](@ref lp_structural), [Dynamic Factor Models](@ref dynamic_factors), [Generalized Dynamic Factor Models](@ref generalized_dfm), [Multivariate Time Series API](@ref api_multivariate).

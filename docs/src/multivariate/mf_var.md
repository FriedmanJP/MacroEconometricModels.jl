# [Mixed-Frequency Bayesian VAR](@id mf_var)

Mixed-frequency Bayesian vector autoregressions (MF-VARs) combine high-frequency macroeconomic indicators with lower-frequency national-accounts aggregates inside a unified high-frequency state-space VAR [durbin_koopman2012, cimadomo2022](@cite). This entry documents Gibbs simulation-smoother estimation (`estimate_mfvar`), latent high-frequency path recovery (`latent_path`), and downstream high-frequency forecasting and impulse response analysis (`forecast`, `irf`).

## Syntax

```julia
mf = estimate_mfvar(data, p; low_freq=Int[], freq_ratio=3, aggregation=:growth,
                    n_draws=1000, burnin=500, prior=:minnesota, hyper=nothing,
                    varnames=String[], seed=nothing, rng=Random.default_rng())
mf = estimate_mfvar(d::TimeSeriesData, p; kwargs...)

z_mean, z_q = latent_path(mf; quantiles=[0.16, 0.5, 0.84])
mf_fc       = forecast(mf, h; kwargs...)
mf_irf      = irf(mf, horizon; kwargs...)
```

## Quick Start

```@setup mfvar_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260405)
md = load_example(:fred_md)
raw = to_matrix(dropna(apply_tcode(md[:, ["INDPRO", "CPIAUCSL"]])))
# Take 72 pre-2020 monthly observations (24 quarters), standardized to unit scale
sub = raw[601:672, :]
Y_hf = (sub .- mean(sub; dims=1)) ./ std(sub; dims=1)
Y_mf = copy(Y_hf)
for t in 1:size(Y_mf, 1)
    t % 3 != 0 && (Y_mf[t, 2] = NaN)
end
```

Estimate a monthly/quarterly Mixed-Frequency BVAR combining standardized monthly US industrial production growth with end-of-quarter CPI inflation observations (`aggregation=:stock`) from FRED-MD [mccracken_ng2016](@cite), and inspect the posterior summary:

```@example mfvar_page
mf_post = estimate_mfvar(Y_mf, 1; low_freq=[2], freq_ratio=3,
                         aggregation=:stock, n_draws=1800, burnin=500,
                         varnames=["IP_Monthly", "CPI_Quarterly"], rng=rng)
report(mf_post)
```

## Model Specification

The MF-VAR defines an ``n``-dimensional VAR(``p``) entirely at the high frequency (for instance, monthly) for the latent vector ``z_t \in \mathbb{R}^n``, while linking observed low-frequency measurements to deterministic temporal aggregates of ``z_t`` [cimadomo2022](@cite):

```math
z_t = c + \sum_{\ell=1}^{p} A_\ell z_{t-\ell} + u_t, \qquad u_t \sim \mathcal{N}(0, \Sigma_u), \qquad y_{i,t}^{\mathrm{lo}} = \sum_{j=1}^{L_i} w_j z_{i, t-j+1}
```

where:
- ``z_{i,t} = y_{i,t}`` identically for every high-frequency series ``i \notin \mathcal{L}``,
- ``y_{i,t}^{\mathrm{lo}}`` is observed at low-frequency reference dates (every ``m = \text{freq\_ratio}`` high-frequency periods, with `NaN` in intermediate periods) for each low-frequency index ``i \in \mathcal{L}``,
- ``w_1, \ldots, w_{L_i}`` are exact temporal aggregation weights determined by `aggregation`: `:stock` (``w = [1]``), `:flow` (``w = [1, \ldots, 1]`` of length ``m``), `:average` (``w = [1/m, \ldots, 1/m]``), or `:growth` (triangular weights of length ``2m - 1`` mapping monthly log-differences into quarterly log-differences of quarterly averages, e.g., ``\frac{1}{3}[1, 2, 3, 2, 1]`` for ``m = 3``).

## Empirical Usage

### High-Frequency Forecasting

Because the Gibbs sampler retains joint draws of ``(B, \Sigma, Z_{1:T_{\mathrm{hf}}})``, calling `forecast` on `MFVARPosterior` iterates each parameter draw forward from the smoothed latent high-frequency state, yielding monthly forecasts for both monthly indicators and the interpolated quarterly aggregate:

```@example mfvar_page
mf_fc = forecast(mf_post, 6; conf_level=0.68, rng=rng)
report(mf_fc)
```

Because `latent_path(mf_post)` returns the posterior mean ``T_{\mathrm{hf}} \times n`` matrix and credible-band array ``T_{\mathrm{hf}} \times n \times n_q``, researchers can verify directly that interpolated monthly series aggregate without error to every observed quarter-end value while incorporating within-quarter information from the monthly industrial production series.

### High-Frequency Structural Impulse Responses

Passing `MFVARPosterior` directly to `irf` computes high-frequency Bayesian structural impulse responses at the monthly cadence while accounting for both parameter uncertainty and latent-state interpolation uncertainty:

```@example mfvar_page
mf_irf = irf(mf_post, 12; n_draws=150)
report(mf_irf)
```

Compared with aggregating monthly industrial production down to quarterly frequency, the mixed-frequency formulation avoids temporal aggregation bias and preserves timely monthly transmission dynamics.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `low_freq` | `Vector{Int}` | `Int[]` | Column indices observed at the lower frequency (with `NaN` between observation dates). |
| `freq_ratio` | `Int` | `3` | High-frequency periods per low-frequency period (`3` for monthly/quarterly, `12` for monthly/annual). |
| `aggregation` | `Union{Symbol,Vector{Symbol}}` | `:growth` | Temporal aggregation rule (`:growth`, `:flow`, `:average`, or `:stock`), either scalar or per-low-frequency series. |
| `n_draws` | `Int` | `1000` | Number of retained Gibbs draws after burn-in. |
| `burnin` | `Int` | `500` | Number of initial Gibbs iterations discarded before retention. |
| `prior` | `Symbol` | `:minnesota` | Conjugate prior on the high-frequency VAR (`:minnesota` or `:diffuse`). |
| `hyper` | `Union{Nothing,MinnesotaHyperparameters}` | `nothing` | Optional fixed `MinnesotaHyperparameters` (`nothing` uses calibrated Minnesota defaults). |
| `varnames` | `Vector{String}` | `String[]` | Optional variable names (empty defaults to `["y1", ..., "yn"]`; inherited from `TimeSeriesData`). |
| `quantiles` | `Vector{<:Real}` | `[0.16, 0.5, 0.84]` | Posterior quantile levels returned by `latent_path` (`DEFAULT_QUANTILES_MACRO`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for Gibbs and Durbin–Koopman perturbation draws. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed stored in `manifest` for reproducible draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `MFVARPosterior{T}` | `B_draws`, `Sigma_draws`, `Z_draws`, `data`, `p`, `n`, `T_hf`, `low_freq`, `freq_ratio`, `aggregation`, `varnames`, `manifest` | `n_draws`, `latent_path`, `forecast`, `irf`, `report` |
| `BVARForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `horizon`, `conf_level`, `point_estimate`, `varnames` | `point_forecast`, `lower_bound`, `upper_bound`, `report`, `plot_result` |

## Methodology

### Durbin–Koopman Simulation Smoothing

`estimate_mfvar` casts the high-frequency VAR into a companion state of dimension ``n L`` where ``L = \max(p, \max_i L_i)`` and alternates two Gibbs steps:
1. Conditional on ``(B, \Sigma)``, sample the full latent trajectory ``Z_{1:T_{\mathrm{hf}}}`` via the simulation smoother of [durbin_koopman2012](@citet), conditioning on the observed ragged-edge vector at each period ``t`` with exact zero measurement error so observed low-frequency aggregates hold identically.
2. Conditional on ``Z_{1:T_{\mathrm{hf}}}``, draw ``(B, \Sigma)`` from the exact conjugate Normal–Inverse-Wishart posterior augmented by Minnesota dummy observations.

### Error Diagnostics

- Non-positive lag order `p < 1`, `freq_ratio < 2`, `n_draws < 1`, negative `burnin`, invalid `low_freq` indices outside `1:n`, or unknown `aggregation` / `prior` tokens throw `ArgumentError`.
- Missing (`NaN`) observations inside columns not listed in `low_freq`, or low-frequency columns containing zero non-`NaN` observations, throw `ArgumentError`.
- For dedicated real-time ragged-edge nowcasting with mixed-frequency BVAR or dynamic factor news decompositions, see [Mixed-Frequency BVAR Nowcasting](@ref nowcast_bvar) and [Dynamic Factor Nowcasting](@ref nowcast_dfm).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Bayesian Vector Autoregression](@ref bvar), [Time-Varying Parameter VAR](@ref tvp_var), [Mixed-Frequency BVAR Nowcasting](@ref nowcast_bvar), [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Multivariate Time Series API](@ref api_multivariate).

# [Proxy SVAR](@id svar_proxy)

Proxy (external-instrument) structural VARs identify structural shocks by correlating reduced-form VAR innovations with external narrative or high-frequency surprise instruments that satisfy relevance and exogeneity without imposing contemporaneous zero or sign restrictions [mertens_ravn2013, stock_watson2018](@cite). This entry documents external-instrument identification (`identify_proxy`) and weak-instrument-robust Anderson–Rubin confidence bands (`proxy_ar_band`).

## Syntax

```julia
px = identify_proxy(model, Z::AbstractMatrix; shocks=1:size(Z, 2),
                    normalize=:unit_effect, align=true, normalize_var=1,
                    instrument_names=nothing, shock_names=nothing)

px = identify_proxy(model, z::AbstractVector; normalize=1, normalize_value=1.0)

ar = proxy_ar_band(model, z; horizon=0, normalize_var=1, conf_level=0.68,
                   n_grid=401, span=20, bandwidth=0, responses=nothing)
```

## Quick Start

```@setup svar_proxy_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260413)
mp = load_example(:mp_shocks)
# Slice the valid 1969Q1-2007Q4 Romer-Romer / Wieland-Yang sample (156 quarters, zero NaNs)
mp_rr = dropna(mp[:, ["ygap", "infl", "ffr", "rr"]])
var_mp = estimate_var(mp_rr[:, ["ygap", "infl", "ffr"]], 4)
z_rr = vec(to_matrix(mp_rr[:, ["rr"]]))
```

Identify the US monetary policy shock in a 4-lag quarterly VAR using the updated [romer_romer2004](@citet) narrative shock series from [wieland_yang2020](@citet) and [mckay_wolf2023](@citet), normalized to a 1-percentage-point impact increase in the federal funds rate (`normalize_var=3`), and inspect the impact vector, first-stage ``F``-statistic, and reliability ratio:

```@example svar_proxy_page
px_rr = identify_proxy(var_mp, reshape(z_rr, :, 1);
                       normalize=:unit_effect, normalize_var=3,
                       instrument_names=["Romer-Romer"],
                       shock_names=["Monetary", "Unid 1", "Unid 2"])
report(px_rr)
```

## Model Specification

Let ``u_t = B_0 \varepsilon_t`` denote the reduced-form VAR residuals partitioned into ``k`` target shocks ``\varepsilon_{1,t}`` and ``n - k`` non-target shocks ``\varepsilon_{2,t}``. An external ``k``-dimensional instrument ``Z_t`` identifies the impact columns ``B_{0,1} \in \mathbb{R}^{n \times k}`` under two moment conditions [mertens_ravn2013, stock_watson2018](@cite):

```math
\mathbb{E}[Z_t \varepsilon_{1,t}'] = \Phi \;\; (\operatorname{rank}\Phi = k), \qquad \mathbb{E}[Z_t \varepsilon_{2,t}'] = 0, \qquad \hat{\Sigma}_{uz} = \frac{1}{T_{\mathrm{eff}} - 1} \tilde{U}' \tilde{Z} = \hat{B}_{0,1} \hat{\Phi}'
```

where:
- ``\tilde{U}`` and ``\tilde{Z}`` are demeaned reduced-form VAR residuals and aligned proxy observations over the common valid sample of length ``T_{\mathrm{eff}}``,
- ``\hat{\Sigma}_{uz} \in \mathbb{R}^{n \times k}`` is the sample cross-covariance between residuals and proxies, which identifies the relative impact vector ``b_1 / b_{1,i^*}`` immediately for ``k = 1`` without inverting ``\hat{\Sigma}_u``,
- `normalize=:unit_effect` scales the impact column so ``B_{0}[i^*, 1] = 1`` at `normalize_var` ``i^*``, whereas `normalize=:unit_variance` scales ``b_1`` to a one-standard-deviation structural shock yielding an orthogonal rotation column ``q_1 = L^{-1} b_1``.

To guard against weak-instrument distortion of delta-method standard errors, `proxy_ar_band` inverts the [anderson_rubin1949](@citet) test over a grid of candidate relative impulse responses ``\theta_{h,j}`` following [montiel_olea_stock_watson2021](@citet) and [plagborg_moller_wolf2021](@citet):

```math
\mathcal{C}_{1-\alpha}^{\mathrm{AR}}(h, j) = \left\{\theta \in \mathbb{R} : \mathrm{AR}_{h,j}(\theta) \le c_{1-\alpha}\right\}, \qquad w_{t,h,j}(\theta) = y_{j,t+h} - \theta y_{i^*, t}
```

where:
- ``\mathrm{AR}_{h,j}(\theta)`` tests ``H_0: \gamma_{h,j}(\theta) = 0`` in the local-projection regression of ``w_{t,h,j}(\theta)`` on the instrument ``z_t`` controlling for VAR lags,
- ``\mathcal{C}_{1-\alpha}^{\mathrm{AR}}(h, j)`` achieves valid coverage regardless of first-stage instrument strength and may be bounded, disjoint, or unbounded when the instrument is weak.

## Empirical Usage

### Unit-Variance Structural Impulse Responses

Switching to `normalize=:unit_variance` places the identified monetary policy shock on a unit-standard-deviation scale with an orthonormal `Q` matrix suitable for computing structural impulse responses directly via `irf`:

```@example svar_proxy_page
px_uv = identify_proxy(var_mp, reshape(z_rr, :, 1);
                       normalize=:unit_variance, normalize_var=3,
                       instrument_names=["Romer-Romer"],
                       shock_names=["Monetary", "Unid 1", "Unid 2"])
ir_px = irf(var_mp, 12; method=:proxy, instruments=z_rr,
            normalize=:unit_variance, normalize_var=3,
            shock_names=px_uv.shock_names)
report(ir_px)
```

Because `px_uv.is_partial == true` (only ``k = 1`` of ``n = 3`` shocks is identified), only the first column (`Monetary`) carries a structural interpretation; the trailing orthogonal-complement columns are arbitrary basis vectors and should not be interpreted economically.

### Weak-Instrument-Robust Anderson–Rubin Bands

Even when the first-stage ``F``-statistic exceeds the [staiger_stock1997](@citet) rule-of-thumb threshold of 10, comparing standard Wald intervals against Anderson–Rubin test-inversion bands via `proxy_ar_band` confirms whether finite-sample instrument noise widens multi-horizon response uncertainty:

```@example svar_proxy_page
ar_res = proxy_ar_band(var_mp, z_rr; horizon=8, normalize_var=3,
                       conf_level=0.68, n_grid=121)
report(ar_res)
```

![Weak-instrument-robust Anderson-Rubin confidence band for proxy SVAR](../assets/plots/anderson_rubin_ci.svg)
![Weak-instrument-robust Anderson-Rubin confidence band for proxy SVAR (dark)](../assets/plots/anderson_rubin_ci_dark.svg)

At impact horizon ``h = 0`` for the normalized variable (`ffr`), the unit-effect normalization holds identically (`1.0`), while at horizons ``h \ge 1`` `proxy_ar_band` reports both the Wald interval and the exact AR confidence set alongside boundedness flags.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `shocks` | `AbstractVector{Int}` | `1:size(Z, 2)` | Target shock column indices assigned to the ``k`` identified instruments in `identify_proxy`. |
| `normalize` | `Symbol` | `:unit_effect` | Scaling convention in matrix `identify_proxy` (`:unit_effect` fixes `B0[normalize_var, 1] = 1`; `:unit_variance` yields orthonormal `Q`). |
| `align` | `Bool` | `true` | Automatically trim the leading `p` observations when `Z` has full sample length `T` matching `model.Y`. |
| `normalize_var` | `Int` | `1` | Variable index normalized to unity for single-instrument identification and `proxy_ar_band`. |
| `instrument_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional labels for external instruments displayed in `report`. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional labels for all `n` shock columns. |
| `horizon` | `Int` | `0` | Maximum impulse horizon ``H`` evaluated by `proxy_ar_band` (evaluates `0:horizon`). |
| `conf_level` | `Real` | `0.68` | Confidence coverage for Wald and Anderson–Rubin intervals (`DEFAULT_CI_MACRO`). |
| `n_grid` | `Int` | `401` | Grid resolution for Anderson–Rubin test inversion in `proxy_ar_band`. |
| `span` | `Real` | `20` | Half-width of the AR inversion grid in multiples of the Wald standard error. |
| `bandwidth` | `Int` | `0` | Newey–West HAC lag truncation in `proxy_ar_band` (`0` uses White heteroskedasticity-robust SEs). |
| `responses` | `Union{Nothing,AbstractVector{Int}}` | `nothing` | Subset of response variable indices evaluated in `proxy_ar_band` (`nothing` evaluates all `1:n`). |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `ProxySVARResult{T}` | `Q`, `B0`, `k`, `first_stage_F`, `reliability`, `instrument_names`, `varnames`, `shock_names`, `is_partial` | `point_estimate`, `report` |
| `LPIVARBand{T}` | `horizons`, `responses`, `point`, `wald_lower`, `wald_upper`, `ar_lower`, `ar_upper`, `ar_sets`, `is_bounded`, `is_empty`, `conf_level`, `varnames` | `report`, `plot_result` |

## Methodology

### Instrument Relevance Diagnostics

For ``k = 1`` instrument, `identify_proxy` regresses the normalized reduced-form residual ``u_{i^*, t}`` on the aligned proxy ``z_t`` to compute the heteroskedasticity-robust first-stage ``F``-statistic and the [mertens_ravn2013](@citet) reliability statistic ``\Lambda \in [0, 1]`` measuring the signal-to-noise ratio of the proxy relative to the true structural shock. When ``k > 1`` instruments are supplied, `identify_proxy` identifies the ``k``-dimensional shock subspace from ``\hat{\Sigma}_{uz}`` and separates the ``k`` shocks recursively via Cholesky decomposition of the ``k \times k`` covariance block before completing the remaining ``n - k`` columns via QR orthogonal complement.

### Error Diagnostics

- Non-finite proxy observations over the aligned estimation window (remember `:mp_shocks` stores `NaN` outside published spans—slice with `dropna` first!), mismatched sample lengths when `align=false`, `k < 1` or `k > n`, or `normalize_var` outside `1:n` throw `ArgumentError`.
- Zero covariance between proxy and normalized residual (`B0[normalize_var, 1] == 0`) throws `ArgumentError`; weak instruments with `first_stage_F < 10` emit a relevance warning signaling that `proxy_ar_band` should be used for inference.
- Supplying more than one instrument (`k > 1`) to `proxy_ar_band` throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Instrumental Variable Local Projections](@ref lp_iv), [Zero-Restriction SVAR](@ref svar_zero_restrictions), [Sign-Restricted SVAR](@ref svar_sign_restrictions), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).

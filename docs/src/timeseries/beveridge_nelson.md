# [Beveridge-Nelson Decomposition](@id beveridge_nelson)

The Beveridge-Nelson decomposition partitions an integrated macroeconomic series into a random-walk-with-drift permanent trend—defined as the long-horizon conditional forecast adjusted for drift—and a stationary transitory cycle. This page documents [`filter_beveridge_nelson`](@ref) under both its classical reduced-form ARIMA formulation (`method=:arima`) and the Morley-Nelson-Zivot correlated unobserved-components state-space formulation (`method=:statespace`).

```@setup bn_flt
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

qd = load_example(:fred_qd)
y_gdp = 100.0 .* log.(filter(isfinite, qd[:, "GDPC1"]))

sim_tc = dgp_trend_cycle(rng; trend=:rw, drift=0.05, period=16.0, rho=0.88,
                         sigma_trend=0.25, sigma_cycle=0.8, sigma_noise=0.1, T=180)
y_sim = sim_tc.y
```

## Syntax

```julia
# Classical ARIMA Beveridge-Nelson decomposition (automatic or fixed orders)
r_bn = filter_beveridge_nelson(y; method=:arima, p=:auto, q=:auto, max_terms=500)

# Correlated unobserved-components state-space decomposition (Morley-Nelson-Zivot)
r_uc = filter_beveridge_nelson(y; method=:statespace, cycle_order=2)

# Container-level multi-series filtering
d_cyc = apply_filter(d::TimeSeriesData, :beveridge_nelson; component=:cycle, p=2, q=0)

# Component accessors
tau = trend(r_bn)
cyc = cycle(r_bn)
```

[`filter_beveridge_nelson`](@ref) accepts any real `AbstractVector` or single-column [`TimeSeriesData`](@ref) container.

## Quick Start

Decompose quarterly U.S. real GDP (`GDPC1` from `:fred_qd`, scaled as ``100 \times \ln(\text{GDPC1})``) using an `ARIMA(2, 1, 0)` permanent-transitory filter:

```@example bn_flt
bn_gdp = filter_beveridge_nelson(y_gdp; method=:arima, p=2, q=0)
report(bn_gdp)
```

Estimate the Morley-Nelson-Zivot correlated unobserved-components decomposition on the same real GDP series with an AR(2) cycle:

```@example bn_flt
uc_gdp = filter_beveridge_nelson(y_gdp; method=:statespace, cycle_order=2)
report(uc_gdp)
```

## Model Specification

Let ``y_t`` be an ``I(1)`` series whose first difference admits a stationary, invertible Wold representation ``\Delta y_t = \mu + \psi(L)\varepsilon_t`` with ``\psi(L) = 1 + \sum_{j=1}^{\infty} \psi_j L^j`` and ``\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} (0, \sigma_\varepsilon^2)``. Beveridge and Nelson [beveridge_nelson1981](@cite) define the permanent component ``\tau_t`` as the limiting forecast of ``y_{t+h}`` net of cumulative drift:

```math
\tau_t = \lim_{h \to \infty} \mathbb{E}_t[y_{t+h} - h\mu] = y_t + \sum_{j=1}^{\infty} \psi_j^* \varepsilon_{t-j+1}, \qquad \psi_j^* = \sum_{i=j}^{\infty} \psi_i
```

where:
- ``\mu = \mathbb{E}[\Delta y_t]`` is the constant drift rate of the permanent trend
- ``\psi(1) = 1 + \sum_{j=1}^{\infty} \psi_j`` is the long-run multiplier measuring the permanent effect of a unit innovation ``\varepsilon_t`` on the level of ``y``
- ``\tau_t = \mu + \tau_{t-1} + \psi(1)\varepsilon_t`` follows a pure random walk with drift driven by the same single innovation ``\varepsilon_t``
- ``c_t = y_t - \tau_t = -\sum_{j=1}^{\infty} \psi_j^* \varepsilon_{t-j+1}`` is the stationary transitory cycle, negatively correlated with trend shocks whenever ``\psi(1) > 1``

Setting `method=:statespace` estimates the correlated unobserved-components (UC-UR) model of [morley_nelson_zivot2003](@cite), allowing distinct yet arbitrarily correlated permanent and transitory shocks:

```math
y_t = \tau_t + c_t, \qquad \tau_t = \mu + \tau_{t-1} + \eta_t, \qquad \phi(L) c_t = \varepsilon_t, \qquad \operatorname{Corr}(\eta_t, \varepsilon_t) = \rho \in (-1, 1)
```

where:
- ``\tau_t`` is a random walk with drift ``\mu`` and innovation variance ``\sigma_\eta^2``
- ``c_t`` is a stationary zero-mean AR(``k``) cycle with ``k = \text{cycle\_order} \in \{1, 2\}`` and innovation variance ``\sigma_\varepsilon^2``
- ``\rho`` is the unconstrained contemporaneous shock correlation; restricting ``\rho = 0`` yields the classical smooth UC cycle, whereas estimating ``\rho`` freely reconciles the UC and Beveridge-Nelson cycles on postwar U.S. GDP

## Empirical Usage

### Automatic ARIMA Order Selection

When `p=:auto` and `q=:auto`, [`filter_beveridge_nelson`](@ref) fits candidate ARMA specifications [box_jenkins1970](@cite) to ``\Delta y_t`` via [`auto_arima`](@ref), computes the truncated MA(``\infty``) weights up to `max_terms`, and reports the resulting drift and long-run multiplier ``\psi(1)``:

```@example bn_flt
bn_auto = filter_beveridge_nelson(y_gdp; method=:arima, p=:auto, q=:auto)
report(bn_auto)
```

Because U.S. real GDP growth exhibits positive low-order autocorrelation, ``\psi(1) > 1`` implies that permanent shocks overshoot their impact effect, yielding a trend component that is more volatile than observed output and a correspondingly smaller, rapidly mean-reverting cycle [beveridge_nelson1981](@cite).

![Beveridge-Nelson trend and cycle decomposition](../assets/plots/filter_bn.svg)
![Beveridge-Nelson trend and cycle decomposition (dark)](../assets/plots/filter_bn_dark.svg)

### Correlated Unobserved Components

Comparing AR(1) and AR(2) cycle specifications under `method=:statespace` illustrates how allowing richer cyclical dynamics affects the extracted permanent component on U.S. real GDP:

```@example bn_flt
uc_gdp_ar1 = filter_beveridge_nelson(y_gdp; method=:statespace, cycle_order=1)
report(uc_gdp_ar1)
```

### Reduced-Form Versus State-Space Recovery

On the calibrated random-walk-plus-cycle DGP (`sim_tc`), where permanent and transitory shocks are generated by two separate innovations, comparing `:arima` and `:statespace` shows how the two-shock state-space estimator tracks the smooth latent trend while the single-shock reduced-form BN filter attributes more movement to the permanent component:

```@example bn_flt
bn_sim = filter_beveridge_nelson(y_sim; method=:arima, p=2, q=0)
report(bn_sim)
```

```@example bn_flt
uc_sim = filter_beveridge_nelson(y_sim; method=:statespace, cycle_order=2)
report(uc_sim)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:arima` | Decomposition backend: `:arima` (Beveridge-Nelson Wold expansion) or `:statespace` (Morley-Nelson-Zivot correlated UC) |
| `p` | `Union{Int,Symbol}` | `:auto` | AR order of ``\Delta y_t`` when `method=:arima` (`:auto` selects order via `auto_arima`) |
| `q` | `Union{Int,Symbol}` | `:auto` | MA order of ``\Delta y_t`` when `method=:arima` (`:auto` selects order via `auto_arima`) |
| `max_terms` | `Int` | `500` | Truncation horizon for the Wold ``\psi_j`` and cumulative ``\psi_j^*`` weights when `method=:arima` |
| `cycle_order` | `Int` | `2` | Autoregressive cycle order (`1` or `2`) when `method=:statespace` |
| `component` | `Symbol` | `:cycle` | Component returned by `apply_filter`: `:cycle` or `:trend` |

## Stored Results

`BeveridgeNelsonFilterResult` subtypes [`AbstractFilterResult`](@ref) and supports [`trend`](@ref), [`cycle`](@ref), [`report`](@ref), [`plot_result`](@ref), and `Tables.jl` extraction.

| Type | Fields | Accessors |
|---|---|---|
| [`BeveridgeNelsonFilterResult`](@ref)`{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `drift::T`, `long_run_multiplier::T`, `arima_order::Tuple{Int,Int,Int}`, `T_obs::Int` | `trend`, `cycle`, `report`, `plot_result`, `Tables.columns` |

## Methodology

### Wold Expansion Recursion

Under `method=:arima`, [`filter_beveridge_nelson`](@ref) differences ``y_t`` to form ``\Delta y_t``, fits an ``\operatorname{ARMA}(p, q)`` model (storing `arima_order = (p, 1, q)`), and evaluates the Wold impulse weights recursively via ``\psi_0 = 1`` and ``\psi_j = \theta_j + \sum_{i=1}^{\min(j, p)} \phi_i \psi_{j-i}`` up to `max_terms` [hamilton1994](@cite). The long-run multiplier is computed analytically as ``\psi(1) = (1 + \sum_{k=1}^q \theta_k) / (1 - \sum_{i=1}^p \phi_i)`` whenever the AR polynomial is stationary, and the transitory cycle is reconstructed directly from the estimated innovations ``\hat{\varepsilon}_t`` so that ``\tau_t + c_t = y_t`` holds identically at every date ``t = 1, \ldots, T``.

### Correlated State-Space Likelihood

Under `method=:statespace`, the trend and AR(``k``) cycle form a ``(1 + k)``-dimensional linear-Gaussian state space with observation loading ``Z = [1, 1, 0, \ldots]``, zero measurement noise, and full ``2 \times 2`` state-innovation covariance parameterized via unconstrained ``(\mu, \phi, \log\sigma_\eta^2, \log\sigma_\varepsilon^2, \operatorname{atanh}\rho)`` [morley_nelson_zivot2003](@cite). Stationary AR roots are enforced during Nelder-Mead maximum likelihood over the scalar prediction-error Kalman filter (initialized with diffuse trend variance ``10^6`` and stationary Lyapunov cycle covariance), after which smoothed trend and cycle states are extracted via the Rauch-Tung-Striebel backward smoother.

### Error Diagnostics

- `ArgumentError`: thrown if `length(y) < 10`, `method` is not `:arima` or `:statespace`, `max_terms < 1`, `cycle_order` is not `1` or `2`, or explicit `p` / `q` orders are negative.
- `DataValidationError`: thrown on non-finite (`NaN` / `Inf`) entries in `y`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Hodrick-Prescott Filtering](@ref hp_filter), [Band-Pass Filtering](@ref bandpass_filters), [Hamilton Regression Filter](@ref hamilton_filter), [ARIMA Models](@ref arima), [Unobserved Components Models](@ref unobserved_components), [Univariate Time Series API](@ref api_timeseries).

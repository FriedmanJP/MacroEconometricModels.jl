# [Bridge Equation Nowcasting](@id nowcast_bridge)

Bridge Equation Nowcasting links low-frequency quarterly macroeconomic targets directly to quarterly averages of high-frequency monthly indicators through parsimonious OLS regressions, combining predictions across indicator pairs via the cross-equation median to insulate real-time nowcasts against single-indicator outliers [banbura2023](@cite), [foroni2015](@cite). In `MacroEconometricModels.jl`, [`estimate_nowcast_bridge`](@ref) handles partial-quarter monthly interpolation, pairwise bridge regression estimation, median combination, and unified [`nowcast`](@ref) and [`forecast`](@ref) dispatch.

## Syntax

```julia
# Pairwise bridge equation combination (first nM cols monthly, last nQ cols quarterly)
m_bridge = estimate_nowcast_bridge(Y, nM, nQ;
                                   lagM=1, lagQ=1, lagY=1, dates=nothing)

# Current-quarter nowcast and multi-step quarterly forecast
nc       = nowcast(m_bridge; target_var=nothing)
fc       = forecast(m_bridge, h; target_var=nothing)
```

## Quick Start

```@setup nc_bridge
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202634)

# Build a mixed-frequency US real GDP nowcasting panel from FRED-MD and FRED-QD (1990-2019)
md = load_example(:fred_md)
qd = load_example(:fred_qd)

m_cols = ["INDPRO", "PAYEMS", "UNRATE", "RPI", "HOUST", "CPIAUCSL"]
md_tr = apply_tcode(md[371:732, m_cols])
X_m = md_tr.data[3:end, :]                       # 360 monthly obs (1990-01 to 2019-12)

gdp_raw = qd.data[124:244, 1]                    # GDPC1 (1989Q4 to 2019Q4)
gdp_g = 400.0 .* diff(log.(gdp_raw))             # 120 annualized quarterly GDP growth obs

Y_us_mf = fill(NaN, size(X_m, 1), length(m_cols) + 1)
Y_us_mf[:, 1:length(m_cols)] = X_m
for q in 1:119
    Y_us_mf[3 * q, end] = gdp_g[q]               # Quarter-end observations; final quarter ragged-edge NaN
end
```

Estimate the bridge equation combination across all pairwise combinations of the 6 monthly `FRED-MD` indicators to nowcast fourth-quarter real GDP growth (`GDPC1`):

```@example nc_bridge
m_bridge = estimate_nowcast_bridge(Y_us_mf, 6, 1; lagM=1, lagQ=1, lagY=1)
report(m_bridge)
```

Extract the combined current-quarter GDP nowcast and next-quarter forecast:

```@example nc_bridge
nc_bridge = nowcast(m_bridge)
report(nc_bridge)
```

## Model Specification

Given ``n_M`` monthly indicators and ``n_Q`` quarterly series (with the target quarterly variable placed in column ``n_M + n_Q``), bridge estimation first fills interior monthly gaps and ragged-edge months, averages observed months within each quarter (including partial current-quarter averages when only one or two months are published), and fits one bridge equation per unordered pair of monthly indicators ``(m_1, m_2)`` [banbura2023](@cite):

```math
y_q^{(j)} = c_j + \sum_{\ell=0}^{L_M} \beta_{j,\ell}' \, \bar{x}_{q-\ell}^{(m_1, m_2)}
          + \sum_{\ell=1}^{L_Q} \gamma_{j,\ell}' \, z_{q-\ell}^{Q}
          + \sum_{\ell=1}^{L_Y} \phi_{j,\ell} \, y_{q-\ell} + \eta_q^{(j)}, \qquad
\hat{y}_q = \operatorname{median}_{1 \le j \le M} \hat{y}_q^{(j)}
```

where:
- ``\bar{x}_q^{(m_1, m_2)} \in \mathbb{R}^2`` holds the quarterly averages of monthly indicators ``m_1`` and ``m_2`` in bridge equation ``j``,
- ``z_q^{Q} \in \mathbb{R}^{n_Q - 1}`` collects any non-target quarterly indicators included with ``L_Q`` (`lagQ`) lags,
- ``L_M, L_Q, L_Y`` correspond to `lagM`, `lagQ`, and `lagY`,
- ``M = \binom{n_M}{2}`` (or ``n_M`` when ``n_M < 2``) is the number of individual bridge regressions combined robustly by the cross-equation median ``\hat{y}_q`` [bates_granger1969](@cite).

## Empirical Usage

### Real-Time Partial-Quarter US GDP Nowcasting

Because `estimate_nowcast_bridge` uses ceiling division ``\lceil T / 3 \rceil`` to construct the quarterly table, a current quarter with only one or two published monthly observations receives its own partial-quarter average automatically without discarding timely releases [giannone_reichlin2006](@cite). Individual equation trajectories are stored in `m_bridge.Y_individual` (`n_quarters × n_equations`), allowing direct inspection of cross-model dispersion alongside the median combination in `m_bridge.Y_nowcast`.

```@example nc_bridge
fc_bridge = forecast(m_bridge, 4; target_var=7)
report(fc_bridge)
```

### Comparing Bridge Lag Specifications

Adding extra monthly and autoregressive quarterly lags (`lagM=2, lagY=2`) captures slower inventory and housing transmission into GDP growth while pairwise regression keeps parameter dimensionality low in each equation:

```@example nc_bridge
m_bridge_l2 = estimate_nowcast_bridge(Y_us_mf, 6, 1; lagM=2, lagQ=1, lagY=2)
report(m_bridge_l2)
```

```@example nc_bridge
report(nowcast(m_bridge_l2))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lagM` | `Int` | `1` | Number of quarterly lags ``L_M`` of the quarterly-aggregated monthly indicator pair (contemporaneous ``\ell = 0`` is always included). |
| `lagQ` | `Int` | `1` | Number of lags ``L_Q`` of non-target quarterly indicators (ignored when `nQ == 1`). |
| `lagY` | `Int` | `1` | Number of autoregressive lags ``L_Y`` of the quarterly target series. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels attached to the result. |
| `target_var` | `Union{Int,Nothing}` | `nothing` | Target column index in `nowcast` and `forecast` (`nothing` selects the quarterly target column). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `NowcastBridge{T}` | `X_sm`, `Y_nowcast` (`n_quarters`), `Y_individual` (`n_quarters × n_equations`), `n_equations`, `coefficients`, `nM`, `nQ`, `lagM`, `lagQ`, `lagY`, `data`, `dates` | `report`, `nowcast`, `forecast`, `predict`, `nobs`, `save_model` |
| `NowcastResult{T}` | `model`, `X_sm`, `target_index`, `nowcast`, `forecast`, `method`, `dates` | `report`, `plot_result`, `save_model` |
| `NowcastForecast{T}` | `values`, `h`, `target_var`, `varnames` | `report`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |

## Methodology

Monthly missing values are filled in two stages prior to aggregation: interior gaps are linearly interpolated between adjacent valid months, and trailing ragged-edge `NaN` entries are carried forward from the most recent release (`_bridge_fill_monthly`). Each quarterly aggregate averages the available monthly observations inside its 3-month block.

Every pairwise bridge equation is estimated by lightly ridge-stabilized OLS ``(X_{\text{eq}}' X_{\text{eq}} + 10^{-6} I)^{-1} X_{\text{eq}}' y_{\text{eq}}`` over the historical quarters where the target series is observed, guarding against near-collinear indicator pairs [banbura2023](@cite). Taking the cross-equation median over valid predictions in each quarter eliminates sensitivity to aberrant individual indicators during turning points without requiring hyperparameter tuning or iterative state-space filtering.

### Error Diagnostics

- `ArgumentError`: thrown when `nM + nQ != size(Y, 2)`, `nQ < 1` (bridge nowcasting requires at least one quarterly target column), `lagM < 0`, or `h < 1` in `forecast`.
- Equations with fewer than three valid quarterly observations or fewer rows than regressors are skipped cleanly (recording empty coefficients and `NaN` predictions) without aborting the median combination.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Mixed-Frequency BVAR Nowcasting](@ref nowcast_bvar), [Nowcast News Decomposition](@ref nowcast_news), [Forecast Combination](@ref forecast_combination), [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Multivariate Time Series API](@ref api_multivariate).

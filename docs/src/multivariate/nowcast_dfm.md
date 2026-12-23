# [Dynamic Factor Nowcasting](@id nowcast_dfm)

Dynamic Factor Nowcasting produces real-time estimates of low-frequency macroeconomic aggregates such as quarterly GDP from asynchronous monthly indicators with arbitrary missing observations and ragged-edge publication delays [banbura_modugno2014](@cite), [giannone_reichlin2006](@cite). In `MacroEconometricModels.jl`, [`estimate_nowcast_dfm`](@ref) fits a mixed-frequency state-space Dynamic Factor Model by Expectation-Maximization with Mariano–Murasawa temporal aggregation, pairing cleanly with unified [`nowcast`](@ref), [`forecast`](@ref), and DFM-based panel imputation ([`balance_panel`](@ref), [`balance_series`](@ref)).

## Syntax

```julia
# Mixed-frequency Dynamic Factor Model (first nM cols monthly, last nQ cols quarterly)
m_dfm  = estimate_nowcast_dfm(Y, nM, nQ;
                              r=2, p=1, idio=:ar1, blocks=nothing,
                              max_iter=100, tol=nothing, dates=nothing)

# Current-quarter nowcast and multi-step monthly forecasts
nc     = nowcast(m_dfm; target_var=nothing)
fc     = forecast(m_dfm, h; target_var=nothing)

# Missing-value balancing via DFM Kalman smoother
ts_bal = balance_series(ts; method=:dfm, r=3, p=2)
pd_bal = balance_panel(pd; method=:dfm, r=3, p=2)
```

## Quick Start

Estimate a mixed-frequency Dynamic Factor Model on 6 monthly `FRED-MD` indicators and quarterly US real GDP (`GDPC1`) from `FRED-QD` [mccracken_ng2016, mccracken_ng2020](@cite), aligned in one call via [`align_data`](@ref), and extract the current-quarter nowcast and next-quarter projection via [`nowcast`](@ref):

```@example nc_dfm
using MacroEconometricModels

md = load_example(:fred_md)
qd = load_example(:fred_qd)
m_cols = ["INDPRO", "PAYEMS", "MANEMP", "UNRATE", "RPI", "RETAILx"]
md_tr = apply_tcode(md[:, m_cols])["1990-01" => "2019-12", :]
qd_tr = apply_tcode(qd[:, ["GDPC1"]])["1990Q1" => "2019Q4", :]
panel_ts = align_data(md_tr, qd_tr; join=:left, target_frequency=Monthly, low_freq_anchor=:end)

# Annualized % growth units matching 400*dlog(GDPC1), with Dec 2019 ragged edge
Y_mf = copy(to_matrix(panel_ts))
Y_mf[:, [1, 2, 3, 5, 6]] .*= 1200.0
Y_mf[:, 7] .*= 400.0
Y_mf[end, 7] = NaN      # 2019Q4 real GDP not yet published
Y_mf[end, 5:6] .= NaN   # Dec 2019 RPI and RETAILx publication lag

m_dfm = estimate_nowcast_dfm(Y_mf, 6, 1; r=2, p=1, idio=:ar1, max_iter=200,
                             varnames=panel_ts.varnames, dates=panel_ts.dates)
@assert m_dfm.converged
report(m_dfm)

nc_dfm = nowcast(m_dfm)
fig_nc = plot_result(nc_dfm)
fig_contrib = plot_result(nc_dfm; view=:contributions)
fig_heatmap = plot_result(nc_dfm; view=:heatmap, var_labels=panel_ts.varnames)
report(nc_dfm)
```

## Model Specification

Let ``Y \in \mathbb{R}^{T \times (n_M + n_Q)}`` stack ``n_M`` monthly indicators ahead of ``n_Q`` quarterly growth-rate series recorded in quarter-end months (``t = 3, 6, 9, \dots``) with `NaN` in non-quarter months and along the asynchronous ragged edge. Following [banbura_modugno2014](@citet), standardized observables load onto ``r`` latent monthly factors ``f_t`` with Mariano–Murasawa ``[1, 2, 3, 2, 1]`` temporal aggregation mapping monthly factor dynamics into quarterly log-difference growth rates:

```math
\begin{aligned}
x_t^M &= \Lambda_M f_t + e_t^M, \qquad
x_t^Q = \Lambda_Q \bigl(f_t + 2 f_{t-1} + 3 f_{t-2} + 2 f_{t-3} + f_{t-4}\bigr) + e_t^Q \\
f_t &= \sum_{\ell=1}^{p} A_\ell f_{t-\ell} + u_t, \qquad
e_{i,t} = \alpha_i e_{i,t-1} + \varepsilon_{i,t}
\end{aligned}
```

where:
- ``x_t^M \in \mathbb{R}^{n_M}`` and ``x_t^Q \in \mathbb{R}^{n_Q}`` are standardized monthly and quarterly observables with missing (`NaN`) rows dynamically omitted from the Kalman update at date ``t``,
- ``f_t \in \mathbb{R}^{r}`` are latent monthly factors (optionally restricted to sectoral blocks via a binary ``N \times n_{\text{blocks}}`` matrix `blocks`),
- ``A_1, \dots, A_p \in \mathbb{R}^{r \times r}`` are factor VAR(``p``) transition matrices and ``u_t \sim \mathcal{N}(0, Q_f)`` are factor innovations,
- ``e_{i,t}`` follows series-specific AR(1) dynamics when `idio=:ar1` (augmented directly into the state vector) or white noise when `idio=:iid`.

## Empirical Usage

### Real-Time Nowcast Trajectory

Calling `nowcast(m_dfm)` returns a [`NowcastResult`](@ref) packaging the smoothed quarterly target trajectory, current-quarter nowcast, and next-quarter forecast. Companion plots render the smoothed trajectory alongside historical releases, variable-level contributions, and the ragged-edge data availability pattern.

![Mixed-frequency nowcast trajectory showing observed quarterly target and current-quarter estimate](../assets/plots/nowcast_result.svg)
![Mixed-frequency nowcast trajectory showing observed quarterly target and current-quarter estimate (dark)](../assets/plots/nowcast_result_dark.svg)

![Indicator contributions to the current-quarter nowcast across variables](../assets/plots/nowcast_contributions.svg)
![Indicator contributions to the current-quarter nowcast across variables (dark)](../assets/plots/nowcast_contributions_dark.svg)

![Ragged-edge data availability and smoothed indicator heatmap](../assets/plots/nowcast_heatmap.svg)
![Ragged-edge data availability and smoothed indicator heatmap (dark)](../assets/plots/nowcast_heatmap_dark.svg)

### Block-Structured Sectoral Factors

Real-world nowcasting panels often combine global business-cycle co-movement with sector-specific cycles (such as hard real activity versus surveys or financial indicators) [banbura_modugno2014](@cite), [foroni2015](@cite). Passing a binary `blocks` matrix restricts each block factor to load solely on its assigned subset of variables while maintaining a global factor across all series:

```@example nc_dfm
blocks_2 = hcat(ones(Int, 7), [1, 1, 1, 1, 0, 0, 1])
m_blk = estimate_nowcast_dfm(Y_mf, 6, 1;
                             r=1, p=1, idio=:ar1, blocks=blocks_2, max_iter=200,
                             varnames=panel_ts.varnames, dates=panel_ts.dates)
@assert m_blk.converged
report(m_blk)
report(nowcast(m_blk))
```

### Multi-Step State-Space Forecasting

Calling [`forecast`](@ref) iterates the estimated monthly state-space transition ``h`` steps forward from the terminal smoothed state and maps predictions back into original variable units (`target_var=7` selects the quarterly target; `target_var=nothing` forecasts all ``N`` columns):

```@example nc_dfm
fc_dfm = forecast(m_dfm, 6; target_var=7)
report(fc_dfm)
```

### Ragged-Edge Panel Imputation

For upstream preprocessing of ragged-edge `TimeSeriesData` containers, [`balance_series`](@ref) invokes the DFM Kalman smoother directly to impute every interior gap and end-of-sample `NaN`:

```@example nc_dfm
ts_m = TimeSeriesData(copy(Y_mf[:, 1:6]); varnames=m_cols,
                      frequency=Monthly, dates=panel_ts.dates)
ts_bal = balance_series(ts_m; method=:dfm, r=2, p=1)
@assert count(isnan, ts_bal.data) == 0
report(ts_bal)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `r` | `Int` | `2` | Number of latent monthly factors per block (`3` in `balance_panel` and `balance_series`). |
| `p` | `Int` | `1` | Factor VAR lag order (`2` in `balance_panel` and `balance_series`). |
| `idio` | `Symbol` | `:ar1` | Idiosyncratic component dynamics: `:ar1` (state-augmented AR(1)) or `:iid` (white noise). |
| `blocks` | `Union{Matrix{Int},Nothing}` | `nothing` | Binary `N × n_blocks` factor-loading restriction matrix (`nothing` assigns all series to one global block). |
| `max_iter` | `Int` | `100` | Maximum Expectation-Maximization iterations. |
| `tol` | `Union{Nothing,Real}` | `nothing` | Relative log-likelihood convergence threshold (`nothing` defaults to `1e-4`). |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels forwarded automatically by `TimeSeriesData` dispatch. |
| `target_var` | `Union{Int,Nothing}` | `nothing` | Column index targeted by `nowcast` (defaults to last column) and `forecast` (defaults to all columns). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `NowcastDFM{T}` | `X_sm`, `F`, `C`, `A`, `Q`, `R`, `Mx`, `Wx`, `Z_0`, `V_0`, `r`, `p`, `blocks`, `loglik`, `n_iter`, `nM`, `nQ`, `idio`, `data`, `converged`, `iterations`, `dates` | `report`, `nowcast`, `forecast`, `nowcast_news`, `predict`, `loglikelihood`, `nobs`, `save_model` |
| `NowcastResult{T}` | `model`, `X_sm`, `target_index`, `nowcast`, `forecast`, `method`, `dates` | `report`, `plot_result`, `save_model` |
| `NowcastForecast{T}` | `values`, `h`, `target_var`, `varnames` | `report`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |

## Methodology

At each monthly date ``t``, rows of the observation matrix ``C`` and diagonal measurement error covariance ``R`` corresponding to `NaN` entries are excluded from the Kalman gain update, handling interior missing observations, quarterly observation scheduling, and asynchronous ragged edges within one linear Gaussian state-space recursion [durbin_koopman2012](@cite), [banbura_modugno2014](@cite). Initial parameters come from PCA on an interpolated panel (`_dfm_init_cond`), after which each EM cycle runs the missing-data Rauch–Tung–Striebel smoother (E-step) and updates ``(C, A, Q, R, Z_0, V_0)`` under the Mariano–Murasawa and block-loading constraints (M-step) until relative log-likelihood improvement drops below `tol`.

Observed non-`NaN` cells are restored verbatim into `X_sm`, while missing monthly and quarterly cells receive their unstandardized Kalman-smoothed expectations ``\hat{X}_{t,i} = \hat{M}_i + \hat{W}_i (C \hat{s}_{t \mid T})_i``. For nonparametric spectral ragged-edge nowcasting without parametric factor-VAR dynamics, see [Generalized Dynamic Factor Models](@ref generalized_dfm) ([altissimo2010](@cite)).

### Error Diagnostics

- `ArgumentError`: thrown when `nM + nQ != size(Y, 2)`, `r < 1`, `p < 1`, `idio` is neither `:ar1` nor `:iid`, `size(blocks, 1) != size(Y, 2)`, or `h < 1` in `forecast`.
- Non-convergence warning: emitted if EM reaches `max_iter` before satisfying `tol`; inspect `m_dfm.converged` and increase `max_iter` or simplify `(r, p)` on noisy panels.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Mixed-Frequency BVAR Nowcasting](@ref nowcast_bvar), [Bridge Equation Nowcasting](@ref nowcast_bridge), [Nowcast News Decomposition](@ref nowcast_news), [Dynamic Factor Models](@ref dynamic_factors), [Missing Data Imputation](@ref missing_data_imputation), [Multivariate Time Series API](@ref api_multivariate).

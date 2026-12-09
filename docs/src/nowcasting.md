# [Mixed-Frequency Nowcasting & News Decomposition](@id nowcasting)

Macroeconomic monitoring requires real-time estimates of low-frequency aggregates such as quarterly GDP from high-frequency monthly indicators published with asynchronous ragged-edge delays. `MacroEconometricModels.jl` implements three mixed-frequency nowcasting architectures — Dynamic Factor Models ([`estimate_nowcast_dfm`](@ref)), Large Bayesian VARs ([`estimate_nowcast_bvar`](@ref)), and Bridge Equation Combinations ([`estimate_nowcast_bridge`](@ref)) — alongside unified [`nowcast`](@ref) and [`forecast`](@ref) dispatch, Bańbura–Modugno vintage news decomposition ([`nowcast_news`](@ref)), and DFM-based missing-value panel balancing ([`balance_panel`](@ref), [`balance_series`](@ref)).

## Syntax

```julia
# 1. Mixed-frequency nowcasting estimators (first nM cols monthly, last nQ cols quarterly)
m_dfm    = estimate_nowcast_dfm(Y, nM, nQ; r=2, p=1, idio=:ar1, blocks=nothing,
                                max_iter=100, tol=nothing, dates=nothing)
m_bvar   = estimate_nowcast_bvar(Y, nM, nQ; lags=5, tol=nothing, max_iter=nothing,
                                 lambda0=0.2, theta0=1.0, miu0=1.0, alpha0=2.0,
                                 prior=:conjugate, theta_cross0=nothing, dates=nothing)
m_bridge = estimate_nowcast_bridge(Y, nM, nQ; lagM=1, lagQ=1, lagY=1, dates=nothing)

# 2. Unified nowcast and multi-step forecast dispatch
nc       = nowcast(model; target_var=nothing)                   # NowcastDFM | NowcastBVAR | NowcastBridge
nc_gdfm  = nowcast(gdfm, X_ragged, h=0; n_lags=2, dates=nothing)
fc       = forecast(model, h; target_var=nothing)               # NowcastForecast{T}

# 3. Vintage news decomposition (series-level & grouped attribution on DFM and BVAR)
news     = nowcast_news(model, X_old, X_new, target_period;
                        target_var=size(X_new, 2), groups=nothing, group_names=nothing)

# 4. Panel and series balancing via DFM Kalman smoother
pd_bal   = balance_panel(pd; method=:dfm, r=3, p=2)
ts_bal   = balance_series(ts; method=:dfm, r=3, p=2)
```

## Quick Start

```@setup nowcast
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202607)

sim_mf = dgp_mixed_frequency_panel(rng; nM=6, nQ=1, T=96, ragged=1, ragged_target=true, burn=60)
Y_new = copy(sim_mf.Y)

Y_old = copy(Y_new)
Y_old[end - 1, 1:3] .= NaN
Y_old[end - 2, 4:6] .= NaN
Y_old[end - 3, 1] += 0.15
```

Estimate a mixed-frequency Dynamic Factor Model (6 monthly series, 1 quarterly target observed every third month with a ragged-edge end of sample) and extract the current-quarter nowcast and next-quarter forecast:

```@example nowcast
m_dfm = estimate_nowcast_dfm(Y_new, 6, 1; r=2, p=1, idio=:ar1, max_iter=40)
nc_dfm = nowcast(m_dfm)
report(nc_dfm)
```

Compare the DFM against a GLP Large Bayesian VAR and a median Bridge Equation Combination on the same mixed-frequency vintage:

```@example nowcast
m_bvar = estimate_nowcast_bvar(Y_new, 6, 1; lags=3, max_iter=80)
m_bridge = estimate_nowcast_bridge(Y_new, 6, 1; lagM=1, lagQ=1, lagY=1)
nc_bvar = nowcast(m_bvar)
nc_bridge = nowcast(m_bridge)
(dfm_now = round(nc_dfm.nowcast; digits=4),
 bvar_now = round(nc_bvar.nowcast; digits=4),
 bridge_now = round(nc_bridge.nowcast; digits=4),
 bridge_eqs = m_bridge.n_equations)
```

## Specification & Usage

All three estimators accept a ``T \times (n_M + n_Q)`` matrix `Y` (or [`TimeSeriesData`](@ref)) whose first ``n_M`` columns are monthly series and final ``n_Q`` columns are quarterly growth rates recorded in quarter-end months (rows ``3, 6, 9, \dots``) with `NaN` in non-quarter months and along the ragged edge.

### Mixed-Frequency Dynamic Factor Model (`estimate_nowcast_dfm`)

Following [banbura_modugno2014](@cite), `estimate_nowcast_dfm` casts standardized monthly and quarterly series into a monthly state space estimated by Expectation-Maximization paired with a missing-data Kalman smoother [durbin_koopman2012](@cite). Quarterly growth rates relate to latent monthly factors through the Mariano–Murasawa temporal aggregation weights ``[1, 2, 3, 2, 1]``:

```math
\begin{aligned}
x_{t}^{M} &= \Lambda_M f_t + e_{t}^{M}, \qquad
x_{t}^{Q} = \Lambda_Q \bigl(f_t + 2 f_{t-1} + 3 f_{t-2} + 2 f_{t-3} + f_{t-4}\bigr) + e_{t}^{Q} \\
f_t &= \sum_{\ell=1}^{p} A_\ell f_{t-\ell} + u_t, \qquad
e_{i,t} = \alpha_i e_{i,t-1} + \varepsilon_{i,t}
\end{aligned}
```

where:
- ``x_{t}^{M} \in \mathbb{R}^{n_M}`` and ``x_{t}^{Q} \in \mathbb{R}^{n_Q}`` are standardized monthly and quarterly observables (with `NaN` rows dropped dynamically from the Kalman update at each date ``t``),
- ``f_t \in \mathbb{R}^{r}`` are latent monthly factors (optionally structured into named blocks via binary `blocks::Matrix{Int}`),
- ``A_1, \dots, A_p`` are factor VAR(``p``) transition matrices and ``u_t \sim \mathcal{N}(0, Q_f)`` are factor innovations,
- ``e_{i,t}`` follows either series-specific AR(1) dynamics (`idio=:ar1`, augmenting the state vector) or white noise (`idio=:iid`).

![Mixed-frequency nowcast trajectory showing observed quarterly target and current-quarter estimate](assets/plots/nowcast_result.svg)
![Mixed-frequency nowcast trajectory showing observed quarterly target and current-quarter estimate (dark)](assets/plots/nowcast_result_dark.svg)

![Indicator contributions to the current-quarter nowcast across variables](assets/plots/nowcast_contributions.svg)
![Indicator contributions to the current-quarter nowcast across variables (dark)](assets/plots/nowcast_contributions_dark.svg)

![Ragged-edge data availability and smoothed indicator heatmap](assets/plots/nowcast_heatmap.svg)
![Ragged-edge data availability and smoothed indicator heatmap (dark)](assets/plots/nowcast_heatmap_dark.svg)

### Large BVAR & Bridge Equations (`estimate_nowcast_bvar`, `estimate_nowcast_bridge`)

- **Large BVAR** ([cimadomo2022](@cite)): `estimate_nowcast_bvar` optimizes Minnesota/GLP shrinkage hyperparameters (`lambda`, `theta`, `miu`, `alpha`) by maximizing log marginal likelihood [giannone_lenza_primiceri2015](@cite), then fills missing quarterly and ragged-edge entries via the companion-form Kalman smoother. Choose `prior=:conjugate` (Normal-Inverse-Wishart dummy observations, integrating out ``\Sigma``) or `prior=:litterman` ([litterman1986](@cite), fixed diagonal ``\Sigma`` admitting an explicit cross-variable tightness hyperparameter `theta_cross0`).
- **Bridge Equations** ([banbura2023](@cite)): `estimate_nowcast_bridge` interpolates and forward-fills missing monthly months, aggregates monthly indicators into quarterly averages (averaging observed months in a partial current quarter), fits one ridge-stabilized OLS bridge regression per pair of monthly indicators ``(m_1, m_2)`` plus lagged quarterly controls and autoregressive target lags, and aggregates predictions across all ``M`` equations by the cross-equation median for robustness to indicator outliers:

```math
y_q^{(j)} = c_j + \sum_{\ell=0}^{L_M} \beta_{j,\ell}' \bar{x}_{q-\ell}^{(m_1, m_2)} + \sum_{\ell=1}^{L_Q} \gamma_{j,\ell}' z_{q-\ell}^{Q} + \sum_{\ell=1}^{L_Y} \phi_{j,\ell}\, y_{q-\ell} + \eta_{q}^{(j)}, \qquad
\hat{y}_q = \operatorname{median}_{1 \le j \le M} \hat{y}_q^{(j)}
```

where:
- ``\bar{x}_q^{(m_1, m_2)}`` are quarterly averages of monthly indicator pair ``(m_1, m_2)`` in bridge equation ``j``,
- ``z_q^{Q}`` collects non-target quarterly indicators and ``L_M, L_Q, L_Y`` correspond to `lagM`, `lagQ`, and `lagY`,
- ``\hat{y}_q`` is the combined quarterly target nowcast stored in `NowcastBridge.Y_nowcast` alongside per-equation paths `Y_individual`.

- **Nonparametric GDFM nowcasting**: On an estimated [`GeneralizedDynamicFactorModel`](@ref), generic `nowcast(gdfm, X_ragged, h; n_lags=2)` applies Wiener–Kolmogorov spectral projection over any ragged-edge pattern, returning point estimates and standard errors in a [`GDFMNowcastResult`](@ref).

```@example nowcast
blocks_2 = hcat(ones(Int, 7), [1, 1, 1, 0, 0, 0, 1])
m_blk = estimate_nowcast_dfm(Y_new, 6, 1; r=1, p=1, blocks=blocks_2, max_iter=15)
m_lit = estimate_nowcast_bvar(Y_new, 6, 1; lags=2, prior=:litterman,
                              theta_cross0=0.5, max_iter=40)
(blk_now = round(nowcast(m_blk).nowcast; digits=4),
 lit_now = round(nowcast(m_lit).nowcast; digits=4),
 lit_theta_cross = round(m_lit.theta_cross; digits=3))
```

```@example nowcast
gdfm_nc = estimate_gdfm(Y_new[1:90, 1:6], 2; r=2)
nc_wk = nowcast(gdfm_nc, Y_new[85:end, 1:6], 0; n_lags=2)
ts_m = TimeSeriesData(copy(Y_new[:, 1:6]); varnames=["m$i" for i in 1:6])
ts_bal = balance_series(ts_m; r=2, p=1)
(wk_m1_now = round(nc_wk.nowcast[1]; digits=4),
 nans_before = count(isnan, ts_m.data),
 nans_after = count(isnan, ts_bal.data))
```

Block-structured DFMs restrict sector factors to subsets of indicators while retaining a global factor, the Litterman BVAR tunes cross-variable shrinkage (`theta_cross`) explicitly, GDFM Wiener–Kolmogorov projection produces ragged-edge nowcasts without parametric factor-VAR assumptions, and [`balance_series`](@ref) fills ragged-edge `NaN` entries inside a [`TimeSeriesData`](@ref) container via the DFM Kalman smoother.

### Vintage News Decomposition (`nowcast_news`)

When a new data vintage ``\Omega_{\text{new}}`` arrives relative to ``\Omega_{\text{old}}``, [`nowcast_news`](@ref) ([banbura_modugno2014](@cite)) decomposes the revision in the target nowcast into three additive components — genuinely **new releases** (cells missing in `X_old` and observed in `X_new`), **data revisions** (cells observed in both vintages whose value changed beyond `1e-9`), and **parameter re-estimation**:

```math
\mathbb{E}\bigl[y_{T^*} \mid \Omega_{\text{new}}\bigr] - \mathbb{E}\bigl[y_{T^*} \mid \Omega_{\text{old}}\bigr]
= \sum_{k=1}^{J} w_k \underbrace{\Bigl(x_{t_k, v_k}^{\text{new}} - \mathbb{E}\bigl[x_{t_k, v_k} \mid \Omega_{\text{base}}\bigr]\Bigr)}_{I_k \text{ (news surprise)}}
+ \underbrace{\Delta_{\text{rev}}}_{\text{data revisions}}
+ \underbrace{\Delta_{\text{reest}}}_{\text{re-estimation}}
```

where:
- ``\Omega_{\text{base}}`` is the old vintage patched with revised historical observations so Bańbura–Modugno news weights price only genuinely new releases,
- ``I_k`` is the forecast surprise of release ``k`` at period ``t_k`` for variable ``v_k``,
- ``w = \mathrm{Cov}(y_{T^*}, I \mid \Omega_{\text{base}})\, \mathrm{Var}(I \mid \Omega_{\text{base}})^{-1}`` are joint Kalman-smoother gain weights built from lagged state cross-covariances ``\mathrm{Cov}(s_{t_a}, s_{t_b} \mid \Omega_{\text{base}})``,
- ``\Delta_{\text{rev}} = \mathbb{E}[y_{T^*} \mid \Omega_{\text{base}}] - \mathbb{E}[y_{T^*} \mid \Omega_{\text{old}}]`` isolates historical revisions at fixed parameters.

Pass `groups` and `group_names` to aggregate release impacts into thematic categories (such as real activity, surveys, or financial conditions) on either `NowcastDFM` or `NowcastBVAR`:

```@example nowcast
news_ser = nowcast_news(m_dfm, Y_old, Y_new, size(Y_new, 1); target_var=7)
news_grp = nowcast_news(m_dfm, Y_old, Y_new, size(Y_new, 1);
                        target_var=7,
                        groups=[1, 1, 1, 2, 2, 2, 3],
                        group_names=["Real Activity", "Surveys & Prices", "GDP"])
report(news_grp)
```

![Nowcast revision news decomposition attributing updates to individual and grouped data releases](assets/plots/nowcast_news.svg)
![Nowcast revision news decomposition attributing updates to individual and grouped data releases (dark)](assets/plots/nowcast_news_dark.svg)

Generate multi-step monthly forecasts via [`forecast`](@ref) and verify that both DFM and BVAR news decompositions satisfy the exact accounting identity:

```@example nowcast
news_bvar = nowcast_news(m_bvar, Y_old, Y_new, size(Y_new, 1);
                         target_var=7,
                         groups=[1, 1, 1, 2, 2, 2, 3],
                         group_names=["Real Activity", "Surveys & Prices", "GDP"])
fc_dfm = forecast(m_dfm, 6; target_var=7)
report(fc_dfm)
```

```@example nowcast
dfm_gap = abs((news_ser.old_nowcast + sum(news_ser.impact_news) +
               news_ser.impact_revision + news_ser.impact_reestimation) - news_ser.new_nowcast)
bvar_gap = abs((news_bvar.old_nowcast + sum(news_bvar.impact_news) +
                news_bvar.impact_revision + news_bvar.impact_reestimation) - news_bvar.new_nowcast)
(n_new_releases = length(news_ser.impact_news),
 dfm_revision_impact = round(news_ser.impact_revision; digits=5),
 dfm_identity_err = round(dfm_gap; digits=12),
 bvar_identity_err = round(bvar_gap; digits=12))
```

All six new monthly releases and the single historical data revision are separated cleanly, and the decomposition balances to machine precision on both state-space engines.

## Options

### `estimate_nowcast_dfm` & `estimate_nowcast_bridge`

| Keyword | Type | Default | Description |
|---|---|---|---|
| `r` | `Int` | `2` | Number of latent monthly factors (`3` in `balance_panel` / `balance_series`). |
| `p` | `Int` | `1` | Factor VAR lag order (`2` in `balance_panel` / `balance_series`). |
| `idio` | `Symbol` | `:ar1` | Idiosyncratic dynamics: `:ar1` (series-specific AR(1) state) or `:iid`. |
| `blocks` | `Union{Matrix{Int},Nothing}` | `nothing` | Binary `N × n_blocks` factor-loading restriction matrix (`nothing` assigns all series to one block). |
| `max_iter` | `Int` | `100` | Maximum EM iterations in `estimate_nowcast_dfm` (`nothing` in `estimate_nowcast_bvar` defaults to `200` / `2000`). |
| `tol` | `Union{Nothing,Real}` | `nothing` | Relative log-likelihood convergence threshold (`1e-4` in DFM; `1e-6` in BVAR). |
| `lagM` | `Int` | `1` | Lags of quarterly-aggregated monthly indicators in `estimate_nowcast_bridge`. |
| `lagQ` | `Int` | `1` | Lags of non-target quarterly indicators in `estimate_nowcast_bridge`. |
| `lagY` | `Int` | `1` | Autoregressive lags of the target quarterly series in `estimate_nowcast_bridge`. |

### `estimate_nowcast_bvar`, `nowcast`, `forecast` & `nowcast_news`

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `5` | Monthly VAR lag order in `estimate_nowcast_bvar`. |
| `prior` | `Symbol` | `:conjugate` | Prior family: `:conjugate` (GLP Normal-Inverse-Wishart) or `:litterman` (fixed diagonal ``\Sigma``). |
| `lambda0` | `Real` | `0.2` | Initial overall Minnesota shrinkage hyperparameter for marginal-likelihood optimization. |
| `theta0` | `Real` | `1.0` | Initial lag-decay exponent (larger values shrink distant lags more strongly). |
| `miu0` | `Real` | `1.0` | Initial sum-of-coefficients prior weight. |
| `alpha0` | `Real` | `2.0` | Initial co-persistence (dummy-initial-observation) prior weight. |
| `theta_cross0` | `Union{Real,Nothing}` | `nothing` | Initial cross-variable relative tightness (`:litterman` only; throws under `:conjugate`). |
| `target_var` | `Union{Int,Nothing}` | `nothing` | Target column index in `nowcast` / `forecast` (`nothing` selects the last column in `nowcast`, all columns in `forecast`; defaults to `size(X_new, 2)` in `nowcast_news`). |
| `groups` | `Union{Vector{Int},Nothing}` | `nothing` | Integer group ID per variable for thematic news aggregation (`nothing` creates one group per series). |
| `group_names` | `Union{Vector{String},Nothing}` | `nothing` | Labels corresponding to `1:maximum(groups)` in `NowcastNews`. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels forwarded automatically by `TimeSeriesData` dispatch. |

## Stored Results

| Result Type | Key Fields | Accessors & Post-Estimation Verbs |
|---|---|---|
| `NowcastDFM{T}` | `X_sm`, `F`, `C`, `A`, `Q`, `R`, `Mx`, `Wx`, `Z_0`, `V_0`, `r`, `p`, `blocks`, `loglik`, `n_iter`, `nM`, `nQ`, `idio`, `data`, `converged`, `dates` | `nowcast`, `forecast`, `nowcast_news`, `report`, `predict`, `loglikelihood`, `nobs`, `save_model` |
| `NowcastBVAR{T}` | `X_sm`, `beta`, `sigma`, `lambda`, `theta`, `miu`, `alpha`, `theta_cross`, `prior`, `lags`, `loglik`, `nM`, `nQ`, `data`, `converged`, `dates` | `nowcast`, `forecast`, `nowcast_news`, `report`, `predict`, `loglikelihood`, `nobs`, `save_model` |
| `NowcastBridge{T}` | `X_sm`, `Y_nowcast`, `Y_individual`, `n_equations`, `coefficients`, `nM`, `nQ`, `lagM`, `lagQ`, `lagY`, `data`, `dates` | `nowcast`, `forecast`, `report`, `predict`, `nobs`, `save_model` |
| `NowcastResult{T}` | `model`, `X_sm`, `target_index`, `nowcast`, `forecast`, `method`, `dates` | `report`, `plot_result` (`:trajectory`, `:contributions`, `:heatmap`), `save_model` |
| `NowcastNews{T}` | `old_nowcast`, `new_nowcast`, `impact_news`, `impact_revision`, `impact_reestimation`, `group_impacts`, `group_names`, `variable_names` | `report`, `plot_result` (`:default`, `:groups`, `:individual`), `save_model` |
| `NowcastForecast{T}` | `values` (`Vector` or `h×N Matrix`), `h`, `target_var`, `varnames` | `report`, `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon` |
| `GDFMNowcastResult{T}` | `nowcast`, `se`, `panel_imputed`, `horizon`, `n_lags`, `observed_mask`, `varnames`, `dates` | `report`, `save_model` |

## Methods & Formulas

- **Missing-data Kalman smoother & EM**: At each month ``t``, rows of the observation matrix ``C`` and diagonal noise ``R`` corresponding to `NaN` cells are omitted from the Kalman gain update so arbitrary interior gaps, mixed-frequency quarterly scheduling, and asynchronous ragged edges are handled in one unified state-space recursion [banbura_modugno2014](@cite), [durbin_koopman2012](@cite). Non-monotonic EM steps are guarded and logged; non-convergence within `max_iter` emits a diagnostic warning.
- **Conjugate vs. Litterman BVAR marginal likelihood**: Under `prior=:conjugate`, dummy observations imply ``\mathrm{Var}(\mathrm{vec}(B)) = \Sigma \otimes (X_d' X_d)^{-1}``, so cross-to-own prior SD ratios are fixed by ``\sqrt{\Sigma_{mm} / \Sigma_{jj}}`` and `theta_cross0` is rejected with `ArgumentError`. Because `:conjugate` integrates out both ``B`` and ``\Sigma`` while `:litterman` holds ``\Sigma`` fixed at ``\mathrm{diag}(\hat{\sigma}_i^2)`` [kadiyala_karlsson1997](@cite), `loglik` values are comparable across lag lengths or hyperparameters within a prior family, not across priors.
- **Exact revision vs. news separation**: `nowcast_news` runs a lagged-covariance smoother (`_kalman_smoother_lag`) on the revised-old baseline ``\Omega_{\text{base}}`` up to the maximum time span between `target_period` and the release dates, solving the joint linear system ``\mathrm{Var}(I)\, w = \mathrm{Cov}(y_{T^*}, I)`` so simultaneous multi-series releases receive correlated joint weights rather than sequential order-dependent updates.
- **Typed diagnostics & guards**: Column-count mismatches (`nM + nQ != size(Y, 2)`), `nQ < 1` in `estimate_nowcast_bridge`, invalid `idio` or `prior` symbols, supplying `theta_cross0` under `prior=:conjugate`, vintage dimension mismatches (`size(X_old) != size(X_new)`), out-of-range `target_period` / `target_var`, or mismatched `group_names` length throw descriptive `ArgumentError`s.

## References

- [altissimo2010](@cite)
- [banbura2023](@cite)
- [banbura_modugno2014](@cite)
- [cimadomo2022](@cite)
- [durbin_koopman2012](@cite)
- [foroni2015](@cite)
- [giannone_lenza_primiceri2015](@cite)
- [giannone_reichlin2006](@cite)
- [kadiyala_karlsson1997](@cite)
- [litterman1986](@cite)

**See also**: [Factor Models, Quantile Factors & FAVAR](@ref factor_favar), [VAR & Bayesian VAR](@ref var_bvar), [ARIMA & State-Space Models](@ref arima_statespace), [Datasets & Transformations](@ref datasets_transforms), [Forecast Evaluation & Combination](@ref forecast_evaluation), [API Reference](@ref api_page).

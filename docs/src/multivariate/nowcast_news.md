# [Nowcast News Decomposition](@id nowcast_news)

Nowcast News Decomposition attributes the change in a real-time macroeconomic nowcast between two consecutive data vintages into exact additive contributions from newly published data releases (weighted by their Kalman-filtered surprises), historical data revisions, and model re-estimation [banbura_modugno2014](@cite), [cimadomo2022](@cite). In `MacroEconometricModels.jl`, [`nowcast_news`](@ref) operates uniformly on both [`NowcastDFM`](@ref) and [`NowcastBVAR`](@ref) state-space models with optional thematic indicator grouping.

## Syntax

```julia
# Series-level or grouped vintage news decomposition on NowcastDFM or NowcastBVAR
news = nowcast_news(model, X_old, X_new, target_period;
                    target_var=size(X_new, 2),
                    groups=nothing, group_names=nothing)
```

## Quick Start

Decompose the 2019Q4 US real GDP (`GDPC1`) nowcast update between consecutive November and December 2019 vintages of `FRED-MD` and `FRED-QD` [mccracken_ng2016, mccracken_ng2020](@cite) on the Dynamic Factor Model, verify the exact accounting identity, and aggregate the eight monthly data releases into thematic macroeconomic groups (`Production and Labor`, `Income and Sales`, `GDP`):

```@example nc_news
using MacroEconometricModels

md = load_example(:fred_md)
qd = load_example(:fred_qd)
m_cols = ["INDPRO", "PAYEMS", "MANEMP", "UNRATE", "RPI", "RETAILx"]
md_tr = apply_tcode(md[:, m_cols])["1990-01" => "2019-12", :]
qd_tr = apply_tcode(qd[:, ["GDPC1"]])["1990Q1" => "2019Q4", :]
panel_ts = align_data(md_tr, qd_tr; join=:left, target_frequency=Monthly, low_freq_anchor=:end)

# December 2019 vintage: all 6 Dec monthly releases observed; 2019Q4 GDP pending
Y_new = copy(to_matrix(panel_ts))
Y_new[:, [1, 2, 3, 5, 6]] .*= 1200.0
Y_new[:, 7] .*= 400.0
Y_new[end, 7] = NaN

# Consecutive November 2019 vintage: Dec activity/labor, Nov income/sales pending + Sep PAYEMS revision
Y_old = copy(Y_new)
Y_old[end, 1:6] .= NaN
Y_old[end - 1, 5:6] .= NaN
Y_old[end - 3, 2] -= 0.25

m_dfm = estimate_nowcast_dfm(Y_new, 6, 1; r=2, p=1, idio=:ar1, max_iter=200,
                             varnames=panel_ts.varnames, dates=panel_ts.dates)
news_ser = nowcast_news(m_dfm, Y_old, Y_new, size(Y_new, 1); target_var=7)
@assert abs((news_ser.old_nowcast + sum(news_ser.impact_news) +
             news_ser.impact_revision + news_ser.impact_reestimation) -
            news_ser.new_nowcast) < 1e-10
report(news_ser)

news_grp = nowcast_news(m_dfm, Y_old, Y_new, size(Y_new, 1);
                        target_var=7,
                        groups=[1, 1, 1, 1, 2, 2, 3],
                        group_names=["Production and Labor", "Income and Sales", "GDP"])
fig_news = plot_result(news_ser)
fig_news_groups = plot_result(news_grp; view=:groups)
fig_news_ind = plot_result(news_grp; view=:individual)
report(news_grp)
```

## Model Specification

When a new data vintage ``\Omega_{\text{new}}`` arrives relative to an earlier vintage ``\Omega_{\text{old}}``, cells change in two distinct ways: **new releases** ``\mathcal{J}_{\text{new}}`` (missing in ``\Omega_{\text{old}}`` and observed in ``\Omega_{\text{new}}``) and **historical revisions** ``\mathcal{J}_{\text{rev}}`` (observed in both vintages whose values changed beyond numerical tolerance). Following [banbura_modugno2014](@citet), let ``\Omega_{\text{base}}`` denote ``\Omega_{\text{old}}`` patched with the revised historical observations in ``\mathcal{J}_{\text{rev}}``. At fixed state-space parameters, the target nowcast revision decomposes exactly as:

```math
\mathbb{E}\bigl[y_{T^*} \mid \Omega_{\text{new}}\bigr] - \mathbb{E}\bigl[y_{T^*} \mid \Omega_{\text{old}}\bigr]
= \sum_{k=1}^{J} w_k \underbrace{\Bigl(x_{t_k, v_k}^{\text{new}} - \mathbb{E}\bigl[x_{t_k, v_k} \mid \Omega_{\text{base}}\bigr]\Bigr)}_{I_k \text{ (news surprise)}}
+ \underbrace{\Delta_{\text{rev}}}_{\text{data revisions}}
+ \underbrace{\Delta_{\text{reest}}}_{\text{re-estimation}}
```

where:
- ``T^*`` (`target_period`) is the target row index and ``v^*`` (`target_var`) is the target column index,
- ``I_k = x_{t_k, v_k}^{\text{new}} - \mathbb{E}[x_{t_k, v_k} \mid \Omega_{\text{base}}]`` is the forecast surprise of release ``k`` (variable ``v_k`` at date ``t_k``),
- ``w = \mathrm{Var}(I \mid \Omega_{\text{base}})^{-1} \mathrm{Cov}(y_{T^*}, I \mid \Omega_{\text{base}})`` solves the joint Kalman-smoother gain system simultaneously across all ``J`` newly published releases,
- ``\Delta_{\text{rev}} = \mathbb{E}[y_{T^*} \mid \Omega_{\text{base}}] - \mathbb{E}[y_{T^*} \mid \Omega_{\text{old}}]`` isolates historical data revisions at fixed parameters, and ``\Delta_{\text{reest}}`` absorbs any residual from parameter re-estimation.

## Empirical Usage

### Grouped Macroeconomic Attribution

Passing `groups` and `group_names` sums the individual release impacts `impact_news` belonging to each economic category into `group_impacts`, enabling headline policy commentary separating real-activity surprises from price or survey releases [giannone_reichlin2006](@cite). Companion visualizations render the total decomposition bar chart, grouped category bars, and individual release waterfalls.

![Nowcast revision news decomposition attributing updates to data releases](../assets/plots/nowcast_news.svg)
![Nowcast revision news decomposition attributing updates to data releases (dark)](../assets/plots/nowcast_news_dark.svg)

![Grouped nowcast news attribution by indicator block](../assets/plots/nowcast_news_groups.svg)
![Grouped nowcast news attribution by indicator block (dark)](../assets/plots/nowcast_news_groups_dark.svg)

![Individual indicator release impacts on the target nowcast](../assets/plots/nowcast_news_individual.svg)
![Individual indicator release impacts on the target nowcast (dark)](../assets/plots/nowcast_news_individual_dark.svg)

### Vintage News Decomposition on Mixed-Frequency BVAR

The identical [`nowcast_news`](@ref) verb dispatches onto a fitted [`NowcastBVAR`](@ref) [cimadomo2022](@cite), casting the companion VAR into state-space form and running the same joint lagged-covariance Kalman smoother over `Y_old` and `Y_new`:

```@example nc_news
m_bvar = estimate_nowcast_bvar(Y_new, 6, 1; lags=2, prior=:conjugate, max_iter=1000, tol=1e-4,
                               varnames=panel_ts.varnames, dates=panel_ts.dates)
news_bvar = nowcast_news(m_bvar, Y_old, Y_new, size(Y_new, 1);
                         target_var=7,
                         groups=[1, 1, 1, 1, 2, 2, 3],
                         group_names=["Production and Labor", "Income and Sales", "GDP"])
@assert abs((news_bvar.old_nowcast + sum(news_bvar.impact_news) +
             news_bvar.impact_revision + news_bvar.impact_reestimation) -
            news_bvar.new_nowcast) < 1e-10
report(news_bvar)
```

Both state-space engines isolate the eight newly published monthly releases from the September 2019 `PAYEMS` historical revision while satisfying the exact vintage accounting identity to machine precision.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `target_var` | `Int` | `size(X_new, 2)` | Column index of the target variable whose nowcast revision is decomposed. |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Optional observation date labels overriding `model.dates`. |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Optional variable display names overriding `model.varnames`. |
| `groups` | `Union{Vector{Int},Nothing}` | `nothing` | Integer group assignment (`1..G`) per variable (`nothing` treats each variable as its own group). |
| `group_names` | `Union{Vector{String},Nothing}` | `nothing` | Human-readable labels aligned with `1:maximum(groups)`. |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `NowcastNews{T}` | `old_nowcast`, `new_nowcast`, `impact_news` (`Vector{T}`), `impact_revision`, `impact_reestimation`, `group_impacts`, `group_names`, `variable_names` | `report`, `plot_result`, `save_model` |

## Methodology

Because Bańbura–Modugno news weights price observations that were **missing** in the baseline information set, treating a revised already-observed historical entry as "news" would conflate measurement revisions with genuine forecast surprises. `_news_vintage_sets` therefore separates new releases (`isnan(X_old[i]) && !isnan(X_new[i])`) from historical revisions (`abs(a - b) > 1e-9 * max(1, abs(a))`), patching historical revisions into `X_base` first so `impact_revision` captures the exact conditional-expectation shift ``\mathbb{E}[y_{T^*} \mid \Omega_{\text{base}}] - \mathbb{E}[y_{T^*} \mid \Omega_{\text{old}}]``.

Next, `_kalman_smoother_lag` runs a lagged-covariance Rauch–Tung–Striebel smoother [durbin_koopman2012](@cite) on ``\Omega_{\text{base}}`` up to ``k_{\max} = \max_k |T^* - t_k|`` lags, assembling exact cross-time state covariances ``\mathrm{Cov}(s_{t_a}, s_{t_b} \mid \Omega_{\text{base}})`` into the ``J \times J`` surprise covariance matrix ``\mathrm{Var}(I)`` and ``J \times 1`` target covariance ``\mathrm{Cov}(y_{T^*}, I)`` [banbura_modugno2014](@cite). Solving ``\mathrm{Var}(I)\, w = \mathrm{Cov}(y_{T^*}, I)`` jointly guarantees that simultaneous releases are order-invariant and add up identically to the total news update.

### Error Diagnostics

- `DimensionMismatch` / `ArgumentError`: thrown when `size(X_old) != size(X_new)`, `size(X_new, 2) != model.nM + model.nQ`, `target_period` falls outside `1:size(X_new, 1)`, `target_var` falls outside `1:size(X_new, 2)`, or `groups` / `group_names` dimensions mismatch the variable count.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Dynamic Factor Nowcasting](@ref nowcast_dfm), [Mixed-Frequency BVAR Nowcasting](@ref nowcast_bvar), [Bridge Equation Nowcasting](@ref nowcast_bridge), [Dynamic Factor Models](@ref dynamic_factors), [Multivariate Time Series API](@ref api_multivariate).

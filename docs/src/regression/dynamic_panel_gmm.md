# [Dynamic Panel GMM](@id dynamic_panel_gmm)

Dynamic linear panel models with lagged dependent variables suffer from Nickell attenuation bias under fixed-effects estimation when the time dimension ``T`` is short relative to the cross-section ``N``. `MacroEconometricModels.jl` implements two-step Arellano–Bond Difference GMM (`model=:ab`) and Blundell–Bond System GMM (`model=:bb`) inside [`estimate_panel_reg`](@ref), complete with Windmeijer finite-sample variance corrections, Arellano–Bond AR(1) and AR(2) residual autocorrelation tests, Hansen ``J`` overidentification diagnostics, and instrument-proliferation controls (`collapse`, `max_lag_endo`, `pca_instruments`).

## Syntax

```julia
# Two-step Arellano–Bond Difference GMM (:ab) or Blundell–Bond System GMM (:bb)
m = estimate_panel_reg(pd, depvar, indepvars;
                       model=:bb,
                       collapse=false,
                       min_lag_endo=2,
                       max_lag_endo=99,
                       pca_instruments=false,
                       pca_max_components=0)
```

## Quick Start

```@setup dyn_panel
using MacroEconometricModels, DataFrames, LinearAlgebra, Statistics

ddcg = load_example(:ddcg)
pd_ddcg = let df_raw = DataFrame(id=ddcg.group_id, year=ddcg.time_id,
                                 y=ddcg.data[:, findfirst(==("y"), ddcg.varnames)],
                                 dem=ddcg.data[:, findfirst(==("dem"), ddcg.varnames)])
    df_win = sort(filter(r -> 1997 <= r.year <= 2006 && !isnan(r.y) && !isnan(r.dem), df_raw),
                  [:id, :year])
    cnts = combine(groupby(df_win, :id), nrow => :n_t)
    full_ids = Set(cnts.id[cnts.n_t .== 10])
    df_10 = filter(r -> r.id in full_ids, df_win)
    ids = Int[]; yrs = Int[]; dys = Float64[]; dems = Float64[]
    for g in groupby(df_10, :id)
        for j in 2:nrow(g)
            push!(ids, g.id[j]); push!(yrs, g.year[j])
            push!(dys, g.y[j] - g.y[j - 1]); push!(dems, g.dem[j])
        end
    end
    xtset(DataFrame(id=ids, year=yrs, dy=dys, dem=dems), :id, :year)
end
```

Estimate a two-step Blundell–Bond System GMM regression on annual real GDP per capita growth (`dy`, in percentage points since `y` is ``100 \times \ln(\text{GDP per capita})``) from the balanced 1998–2006 window of the Acemoglu, Naidu, Restrepo, and Robinson (2019) democracy–GDP panel (`load_example(:ddcg)`; `173` countries, `T = 9`; [acemoglu_naidu_restrepo_robinson2019](@cite)) with collapsed GMM instruments (`collapse=true`):

```@example dyn_panel
m_bb = estimate_panel_reg(pd_ddcg, :dy, [:dem];
                          model=:bb, collapse=true, max_lag_endo=4)
report(m_bb)
```

Contrast System GMM against two-step Arellano–Bond Difference GMM (`model=:ab`) on the same country panel:

```@example dyn_panel
m_ab = estimate_panel_reg(pd_ddcg, :dy, [:dem];
                          model=:ab, collapse=true, max_lag_endo=4)
report(m_ab)
```

## Model Specification

The univariate dynamic panel data model includes a lagged dependent variable alongside strictly exogenous covariates ``x_{it}`` and unobserved unit heterogeneity ``\alpha_i`` ([arellano_bond1991](@cite); [blundell_bond1998](@cite)):

```math
y_{it} = \rho y_{i,t-1} + x_{it}'\beta + \alpha_i + \varepsilon_{it}, \qquad
|\rho| < 1, \qquad
\mathbb{E}[\alpha_i] = \mathbb{E}[\varepsilon_{it}] = \mathbb{E}[\alpha_i \varepsilon_{it}] = 0
```

where:
- ``y_{it}`` is the outcome for unit ``i = 1, \dots, N`` at period ``t = 1, \dots, T``.
- ``\rho`` is the autoregressive persistence parameter; under within-FE, ``\hat{\rho}_{\mathrm{FE}}`` carries downward Nickell bias of order ``O(T^{-1})``.
- ``x_{it} \in \mathbb{R}^k`` is the vector of exogenous regressors with slope vector ``\beta``.
- ``\alpha_i`` is the time-invariant entity effect and ``\varepsilon_{it}`` is a serially uncorrelated idiosyncratic disturbance (``\mathbb{E}[\varepsilon_{it}\varepsilon_{is}] = 0`` for ``t \neq s``).

First-differencing removes ``\alpha_i``, giving ``\Delta y_{it} = \rho \Delta y_{i,t-1} + \Delta x_{it}'\beta + \Delta \varepsilon_{it}``, where ``\Delta y_{i,t-1}`` correlates with ``\Delta \varepsilon_{it} = \varepsilon_{it} - \varepsilon_{i,t-1}``. Arellano–Bond Difference GMM uses lagged levels ``y_{i,t-s}`` (``s \ge 2``) as instruments for the differenced equation. When ``\rho`` is close to unity or ``\sigma_u^2 / \sigma_\varepsilon^2`` is large, lagged levels become weak instruments for first differences; Blundell–Bond System GMM adds the levels equation instrumented by lagged first differences ``\Delta y_{i,t-1}`` under the mean-stationarity condition ``\mathbb{E}[\Delta y_{i,t-1}\alpha_i] = 0`` ([blundell_bond1998](@cite)).

## Empirical Usage

### Dynamic Wage Persistence Across Survey Waves

Estimate dynamic log-wage persistence on the balanced BLS National Longitudinal Survey of Young Women panel (`load_example(:nls_wages)`: `320` respondents across `6` interview waves, 1980–1988; [bls_nls_yw](@cite)). Re-indexing the six ordered survey years (`1980, 1982, 1983, 1985, 1987, 1988`) to contiguous wave numbers `1:6` lets `estimate_panel_reg` track wave-to-wave dynamics while scaling experience (`exper_10`) and tenure (`tenure_10`) in decades:

```@example dyn_panel
nls = load_example(:nls_wages)
pd_nls_dyn = let df_nls = DataFrame(nls.data, nls.varnames)
    wave_map = Dict(t => i for (i, t) in enumerate(sort(unique(nls.time_id))))
    df_nls.id = nls.group_id
    df_nls.wave = [wave_map[t] for t in nls.time_id]
    df_nls.exper_10 = df_nls.exper ./ 10.0
    df_nls.tenure_10 = df_nls.tenure ./ 10.0
    xtset(df_nls, :id, :wave)
end

m_nls_bb = estimate_panel_reg(pd_nls_dyn, :lwage, [:exper_10, :tenure_10, :union];
                              model=:bb, collapse=true, max_lag_endo=4)
m_nls_ab = estimate_panel_reg(pd_nls_dyn, :lwage, [:exper_10, :tenure_10, :union];
                              model=:ab, collapse=true, max_lag_endo=4)
report(m_nls_bb)
report(m_nls_ab)
```

Because individual earnings exhibit strong persistence across waves alongside large unobserved ability heterogeneity ``\alpha_i``, System GMM (`:bb`) adds the lagged-difference moment conditions to sharpen identification of `L.lwage` relative to pure Difference GMM (`:ab`), while `collapse=true` keeps the moment count well below `320` workers.

### Controlling Instrument Proliferation

In standard GMM instrument matrices, the number of moment conditions grows quadratically in ``T`` (Roodman 2009), overfitting endogenous variables and weakening the power of the Hansen ``J`` overidentification test. Alongside the collapsed specification (`collapse=true`) in the Quick Start, compare lag-depth truncation (`max_lag_endo=3`) and principal-component compression (`pca_instruments=true`) on the 1998–2006 democracy–GDP panel:

```@example dyn_panel
m_lag = estimate_panel_reg(pd_ddcg, :dy, [:dem];
                           model=:bb, min_lag_endo=2, max_lag_endo=3)
m_pca = estimate_panel_reg(pd_ddcg, :dy, [:dem];
                           model=:bb, pca_instruments=true, pca_max_components=4)
report(m_lag)
report(m_pca)
```

Every dynamic panel table displays the diagnostic quartet inside its header:
- **Instruments**: total number of moment conditions (keep well below `Number of groups`).
- **AR(1) ``z`` (``p``)**: expected to reject (`p < 0.05`) because ``\Delta \varepsilon_{it} = \varepsilon_{it} - \varepsilon_{i,t-1}`` is mechanically MA(1) when ``\varepsilon_{it}`` is white noise.
- **AR(2) ``z`` (``p``)**: must not reject; significant second-order autocorrelation in differenced residuals invalidates ``y_{i,t-2}`` as an instrument and signals that `min_lag_endo` must be raised to ``3``.
- **Hansen ``J`` (``p``)**: overidentification test of instrument validity; very small p-values indicate invalid moments, whereas p-values approaching `1.00` warn of instrument proliferation.

## Options

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `model` | `Symbol` | `:fe` | Set `:ab` for two-step Arellano–Bond Difference GMM or `:bb` for two-step Blundell–Bond System GMM. |
| `collapse` | `Bool` | `false` | Collapse GMM instrument blocks into one column per lag depth rather than one per time-period–lag cell. |
| `min_lag_endo` | `Int` | `2` | Minimum lag depth of endogenous instruments (raise to `3` if AR(2) test rejects). |
| `max_lag_endo` | `Int` | `99` | Maximum lag depth of endogenous instruments used to cap moment count. |
| `pca_instruments` | `Bool` | `false` | Replace the GMM instrument matrix with its leading principal components. |
| `pca_max_components` | `Int` | `0` | Upper bound on retained PCA instrument components (`0` selects automatically). |

## Stored Results

Dynamic panel fits return a `PanelRegModel{T}` implementing `StatsAPI.RegressionModel` (`coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `islinear`) with default 90% confidence intervals (`DEFAULT_CI_MICRO`), `report`, and `plot_result`.

| Field | Type | Description |
|:------|:-----|:------------|
| `beta` | `Vector{T}` | Two-step GMM estimates ordered as `[L.<depvar>, indepvars...]`. |
| `vcov_mat` | `Matrix{T}` | Full Windmeijer-corrected two-step GMM covariance matrix. |
| `varnames` | `Vector{String}` | Parameter labels beginning with `"L.<depvar>"`. |
| `method` | `Symbol` | `:ab` (Arellano–Bond) or `:bb` (Blundell–Bond). |
| `f_stat`, `f_pval` | `T` | Joint Wald ``F``-statistic and p-value using the full GMM covariance matrix. |
| `dynamic_diagnostics` | `NamedTuple` | `(ar1, ar1_p, ar2, ar2_p, hansen, hansen_df, hansen_p, n_instruments)`. |
| `n_obs`, `n_groups` | `Int` | Effective estimation observations and cross-sectional unit count. |

## Methodology

### Two-Step Moment Weighting

Let ``\Delta w_i = [\Delta y_{i,-1}, \Delta X_i]`` collect the first-differenced regressors for unit ``i`` and ``Z_i`` be the block-diagonal (or collapsed) instrument matrix. Arellano–Bond and Blundell–Bond exploit the orthogonality conditions ([arellano_bond1991](@cite); [blundell_bond1998](@cite)):

```math
\mathbb{E}\!\left[y_{i,t-s}\,\Delta \varepsilon_{it}\right] = 0 \quad (s \ge s_{\min}), \qquad
\mathbb{E}\!\left[\Delta y_{i,t-1}\,(\alpha_i + \varepsilon_{it})\right] = 0
```

where:
- ``s_{\min} = \text{min\_lag\_endo}`` (default ``2``) is the shortest valid lag depth under serially uncorrelated ``\varepsilon_{it}``.
- The first condition defines Difference GMM (`:ab`), while stacking both conditions defines System GMM (`:bb`).
- One-step GMM uses the analytical weighting matrix ``W_1 = (\sum_i Z_i' H Z_i)^{-1}``, and two-step efficient GMM re-weights by ``W_2 = (\sum_i Z_i' \hat{e}_{1,i}\hat{e}_{1,i}' Z_i)^{-1}`` computed from one-step residuals ``\hat{e}_{1,i}``.

### Windmeijer Finite-Sample Variance Correction

Conventional two-step GMM standard errors treat ``W_2`` as non-random and exhibit severe downward finite-sample bias. `estimate_panel_reg` computes the Windmeijer (2005) corrected variance ([windmeijer2005](@cite)):

```math
\widehat{V}_{\mathrm{W}}(\hat{\theta}_2) = \widehat{V}_2 + D\,\widehat{V}_2 + \widehat{V}_2\,D' + D\,\widehat{V}_1\,D'
```

where:
- ``\widehat{V}_1`` and ``\widehat{V}_2`` are the one-step robust and conventional two-step GMM covariance matrices.
- ``D`` is the Jacobian matrix capturing the derivative of the two-step estimator with respect to the one-step residual weighting matrix ``W_2(\hat{\theta}_1)``.

### Residual Specification Diagnostics

Arellano–Bond ``m_1`` and ``m_2`` statistics test first- and second-order serial correlation in the first-differenced residuals ``\Delta \hat{e}_{it}``, accounting for estimation uncertainty in ``\hat{\theta}_2`` via ``\widehat{V}_{\mathrm{W}}``, while the Hansen ``J`` statistic evaluates ``(\sum_i Z_i'\hat{e}_{2,i})' W_2 (\sum_i Z_i'\hat{e}_{2,i}) \sim \chi^2_{L - K}`` with ``L`` instruments and ``K`` estimated parameters.

### Error Diagnostics

- `ArgumentError`: thrown if `depvar` or any regressor in `indepvars` is absent from `pd`, if `model` is unrecognized, if `absorb` is passed alongside `:ab` or `:bb`, or if panel length is too short to form differenced equations and valid lagged instruments.
- Instrument-proliferation warning: `estimate_panel_reg` warns whenever `n_instruments > n_groups` (Roodman 2009); set `collapse=true`, lower `max_lag_endo`, or enable `pca_instruments=true` to keep moment counts disciplined.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Static Linear Panel Models](@ref static_panel), [Pooled Mean Group Models](@ref pooled_mean_group), [Panel Instrumental Variables](@ref panel_iv), [Generalized Method of Moments](@ref gmm), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).

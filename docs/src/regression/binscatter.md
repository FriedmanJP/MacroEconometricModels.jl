# [Covariate-Adjusted Binscatter](@id binscatter)

Covariate-adjusted binscatter summarizes conditional expectations in large cross-sectional, panel, and time-series datasets by partitioning the un-residualized running covariate into equal-count quantile bins, estimating bin indicators jointly with additive linear controls via semi-linear least squares, and plotting covariate-adjusted bin means alongside parametric regression overlays. `MacroEconometricModels.jl` provides native canonical binscatter through `plot_result(data; view=:binscatter, ...)` on [`CrossSectionData`](@ref cross_section_data), [`PanelData`](@ref panel_data), and [`TimeSeriesData`](@ref time_series_data) containers, following the statistical framework of [cattaneo_etal2024](@citet).

## Syntax

```julia
# Cross-sectional or time-series covariate-adjusted binscatter
p = plot_result(cs; view=:binscatter, x="educ", y="lwage",
                controls=nothing, n_bins=0, fit=:ols,
                title="", ncols=0, save_path=nothing)

# Panel binscatter with optional within-entity fixed-effect demeaning
p = plot_result(pd; view=:binscatter, x="ln_k", y="ln_y",
                controls=nothing, demean=:none, n_bins=0, fit=:ols,
                title="", ncols=0, save_path=nothing)
```

## Quick Start

```@setup binscatter_np
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260514)

mroz = load_example(:mroz)
df_mroz = DataFrame(mroz.data, mroz.varnames)
df_work = filter(r -> !isnan(r.lwage), df_mroz)
educ_c = df_work.educ .- mean(df_work.educ)
exper_dec = (df_work.exper .- mean(df_work.exper)) ./ 10.0
cs_work = CrossSectionData(
    hcat(df_work.lwage, df_work.educ, educ_c, exper_dec, exper_dec .^ 2);
    varnames=["lwage", "educ", "educ_c", "exper_dec", "exper_dec2"],
)
```

Construct a covariate-adjusted binscatter of log hourly wages (`lwage`) on years of schooling (`educ`) controlling for centered decade-scaled labor-market experience (`exper_dec`, `exper_dec2`) using the Mroz (1987) married-women labor-supply dataset (`load_example(:mroz)`; [mroz1987](@cite)), and verify by Frisch–Waugh–Lovell that the linear overlay slope matches multivariate OLS:

```@example binscatter_np
p_mroz = plot_result(cs_work; view=:binscatter, x="educ", y="lwage",
                     controls=["exper_dec", "exper_dec2"], n_bins=12, fit=:ols)
X_mroz = hcat(ones(nrow(df_work)), df_work.educ, exper_dec, exper_dec .^ 2)
m_fwl = estimate_reg(df_work.lwage, X_mroz; cov_type=:hc1,
                     varnames=["_cons", "educ", "exper_dec", "exper_dec2"])
report(m_fwl)
```

## Model Specification

Given observations ``\{(y_i, x_i, w_i)\}_{i=1}^n`` with scalar outcome ``y_i``, running covariate ``x_i``, and control vector ``w_i \in \mathbb{R}^q`` (entity-demeaned first when `demean=:within` on a `PanelData`), canonical semi-linear binscatter partitions the un-residualized ``x_i`` into ``J`` equal-count quantile bins, jointly estimates bin effects ``\gamma`` and control slopes ``\delta`` by OLS, and evaluates the binned conditional expectation at the sample control mean ``\bar{w}`` ([cattaneo_etal2024](@cite)):

```math
y_i = \sum_{j=1}^{J} \mathbf{1}\{x_i \in \mathcal{B}_j\}\,\gamma_j + w_i'\delta + \varepsilon_i, \qquad
\bar{y}_j = \hat{\gamma}_j + \bar{w}'\hat{\delta}, \qquad
\bar{x}_j = \frac{1}{n_j}\sum_{i \in \mathcal{B}_j} x_i
```

where:
- ``\mathcal{B}_1, \dots, \mathcal{B}_J`` partition the sample into ``J`` equal-count quantile bins ordered by the un-residualized ``x_i`` (`n_bins=0` defaults to ``J = 20``),
- ``(\hat{\gamma}, \hat{\delta})`` solve the semi-linear least-squares regression via within-bin demeaning, avoiding the bias induced by pre-residualizing ``x_i`` when ``\mathbb{E}[y \mid x, w] = \mu(x) + w'\delta`` is nonlinear in ``x``,
- ``\bar{y}_j`` evaluates the fitted bin conditional mean at the sample average control vector ``\bar{w}`` (and ``\tilde{y}_i = y_i - (w_i - \bar{w})'\hat{\delta}`` aligns the parametric overlay with ``(\bar{x}_j, \bar{y}_j)``),
- ``n_j = |\mathcal{B}_j|`` is the observation count in bin ``j``.

Alongside the binned means, the linear slope reported by `fit=:ols` equals the exact partial slope ``\hat{\beta}_x`` from the full multivariate regression ``y_i = \alpha + \beta_x x_i + w_i'\gamma + \varepsilon_i`` by the Frisch–Waugh–Lovell theorem ([greene2018](@cite)).

## Empirical Usage

### Cross-Sectional Wage Profile

Render a 20-bin canonical covariate-adjusted binscatter with both linear (`fit=:ols`) and quadratic (`fit=:quadratic`) overlays to screen for nonlinearity in returns to schooling controlling for experience:

```@example binscatter_np
p_quad = plot_result(cs_work; view=:binscatter, x="educ_c", y="lwage",
                     controls=["exper_dec", "exper_dec2"], n_bins=12, fit=:quadratic)
X_quad = hcat(ones(nrow(df_work)), educ_c, educ_c .^ 2, exper_dec, exper_dec .^ 2)
m_quad = estimate_reg(df_work.lwage, X_quad; cov_type=:hc1,
                      varnames=["_cons", "educ_c", "educ_c2", "exper_dec", "exper_dec2"])
report(m_quad)
```

In large microeconomic datasets where raw scatterplots suffer from heavy overplotting, the binned means reveal whether the conditional mean is approximately linear or exhibits curvature across the support of `x`:

![Covariate-adjusted canonical binscatter of wage on schooling controlling for ability](../assets/plots/binscatter.svg)
![Covariate-adjusted canonical binscatter of wage on schooling controlling for ability (dark)](../assets/plots/binscatter_dark.svg)

### Within-Panel Binscatter

On a [`PanelData`](@ref panel_data) container, setting `demean=:within` subtracts entity means prior to Frisch–Waugh–Lovell control projection so the binscatter linear overlay equals the within fixed-effects slope from [`estimate_panel_reg`](@ref) ([baltagi2021](@cite)). Apply within-country binscatter to the Penn World Table 10.01 OECD panel (`load_example(:pwt)`; [feenstra_etal2015](@cite)):

```@example binscatter_np
pwt = load_example(:pwt)
df_pwt = DataFrame(pwt.data, pwt.varnames)
df_pwt.country = pwt.group_names[pwt.group_id]
df_pwt.year = pwt.time_id
mask = .!isnan.(df_pwt.rgdpna) .& .!isnan.(df_pwt.rnna) .&
       .!isnan.(df_pwt.emp) .& .!isnan.(df_pwt.hc) .&
       (df_pwt.rgdpna .> 0) .& (df_pwt.rnna .> 0) .& (df_pwt.emp .> 0)
df_p = df_pwt[mask, [:country, :year]]
df_p.ln_y = log.(df_pwt.rgdpna[mask] ./ df_pwt.emp[mask])
df_p.ln_k = log.(df_pwt.rnna[mask] ./ df_pwt.emp[mask])
df_p.hc   = df_pwt.hc[mask]
pd_pwt = xtset(df_p, :country, :year)

p_panel = plot_result(pd_pwt; view=:binscatter, x="ln_k", y="ln_y",
                      controls=["hc"], demean=:within, n_bins=20, fit=:ols)
m_fe_fwl = estimate_panel_reg(pd_pwt, :ln_y, [:ln_k, :hc];
                              model=:fe, cov_type=:cluster)
report(m_fe_fwl)
```

Because `demean=:within` removes country fixed effects before partialling out `hc`, the binscatter overlay slope on `ln_k` matches the fixed-effects capital elasticity reported in `m_fe_fwl` to machine precision.

## Options

| Keyword | Type | Default | Description |
|:--------|:-----|:--------|:------------|
| `view` | `Symbol` | `:hist` (`:lines` on `PanelData`) | Set `view=:binscatter` to invoke quantile-binned conditional mean plotting. |
| `x` | `Union{String,Symbol,Int,Nothing}` | `nothing` | Running covariate selector (required for `view=:binscatter`). |
| `y` | `Union{String,Symbol,Int,Nothing}` | `nothing` | Outcome variable selector (required for `view=:binscatter`). |
| `controls` | `Union{AbstractVector,Nothing}` | `nothing` | Additive control variable selectors estimated jointly with bin indicators via semi-linear OLS. |
| `n_bins` | `Int` | `0` | Number of equal-count quantile bins (`0` defaults to `20`). |
| `fit` | `Symbol` | `:ols` | Parametric overlay on covariate-adjusted data: `:ols` (or `:linear`), `:quadratic`, or `:none`. |
| `demean` | `Symbol` | `:none` | Panel entity transform (`PanelData` only): `:none` or `:within`. |
| `title` | `String` | `""` | Custom figure title (`""` generates an automatic descriptive title). |
| `ncols` | `Int` | `0` | Subplot grid columns (`0` uses automatic layout). |
| `save_path` | `Union{AbstractString,Nothing}` | `nothing` | Optional file path to save the rendered `PlotOutput`. |

## Stored Results

`plot_result(...; view=:binscatter)` returns a `PlotOutput` object rendered natively by the pure-Julia graphics engine and exportable via `save_plot(p, path)`.

| Output | Key Properties | Description |
|:-------|:---------------|:------------|
| `PlotOutput` | `html`, `title` | Self-contained interactive figure containing the quantile bin means and optional OLS/quadratic overlay. |
| `RegModel{T}` / `PanelRegModel{T}` | `beta`, `vcov_mat`, `r2_within` | Exact FWL verification regression matching the binscatter linear slope and providing robust/clustered SEs. |

## Methodology

### Semi-Linear Binning Semantics

Canonical semi-linear binscatter estimates the partially linear conditional expectation ``\mathbb{E}[y \mid x, w] = \mu(x) + w'\delta`` accurately even when ``\mu(x)`` is nonlinear and ``x`` correlates with ``w``, because quantile bins are formed on the un-residualized ``x`` before partialling out ``w`` within bins ([cattaneo_etal2024](@cite)). Complete-case filtering drops rows containing `NaN` across `x`, `y`, and `controls`, and within-bin demeaning solves for ``\hat{\delta}`` without forming ill-conditioned dummy normal equations. Equal-count quantile binning allocates ``\lfloor n/J \rfloor`` or ``\lceil n/J \rceil`` observations to each bin so every plotted bin mean carries comparable sampling precision. When strong nonlinear interactions between ``x`` and ``w`` are suspected, cross-check `fit=:quadratic` against direct [`estimate_kernel_reg`](@ref) or spline series regression ([`bspline_basis`](@ref)).

### Error Diagnostics

- `ArgumentError`: thrown if `x` or `y` is omitted (`nothing`) under `view=:binscatter`; if any selector in `x`, `y`, or `controls` is not found in `varnames`; if fewer than `2` complete non-`NaN` observations remain; if `demean` is neither `:none` nor `:within`; or if `fit` is invalid.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Local Polynomial Regression](@ref local_polynomial_regression), [Kernel Density Estimation](@ref kernel_density), [Spline Series Regression](@ref spline_regression), [Linear OLS and WLS Regression](@ref ols_wls), [Static Linear Panel Models](@ref static_panel), [Regression Econometrics API](@ref api_regression), [API Reference](@ref api_page).

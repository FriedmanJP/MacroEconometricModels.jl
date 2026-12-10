# [Panel Cointegration Tests](@id panel_cointegration)

Panel cointegration tests evaluate long-run equilibrium relationships across cross-sectional units while pooling information to overcome the low finite-sample power of single-series cointegration tests. This page documents residual-based heterogeneous and homogeneous tests (`test_pedroni`, `test_kao`), error-correction tests with cross-sectional bootstrap inference (`test_westerlund`), combined system Johansen tests (`test_fisher_johansen`), and heterogeneous panel Granger non-causality testing (`test_dh_causality`).

```@setup panel_cointegration
using MacroEconometricModels, DataFrames, Random, Statistics
rng = Xoshiro(202642)

# Penn World Table 10.01 balanced OECD panel: 10 countries over 1965..2019 (T = 55, N = 10)
pwt = load_example(:pwt)
oecd_codes = ["AUS", "AUT", "BEL", "CAN", "CHE", "DEU", "DNK", "FIN", "FRA", "GBR"]
ids = String[]; yrs = Int[]; ly = Float64[]; lc = Float64[]; dly = Float64[]; dlc = Float64[]
for code in oecd_codes
    g = group_data(pwt, code)
    gdp = log.(to_vector(g, "rgdpna")[16:70] ./ to_vector(g, "pop")[16:70])
    con = log.(to_vector(g, "rconna")[16:70] ./ to_vector(g, "pop")[16:70])
    n_t = length(gdp)
    append!(ids, fill(code, n_t))
    append!(yrs, collect(1965:2019))
    append!(ly, gdp)
    append!(lc, con)
    append!(dly, vcat(0.0, diff(gdp)))
    append!(dlc, vcat(0.0, diff(con)))
end
pd_oecd = xtset(DataFrame(country=ids, year=yrs, ly=ly, lc=lc, dly=dly, dlc=dlc),
                :country, :year)
```

## Syntax

```julia
# Residual-based panel cointegration tests (H0: no cointegration)
r_ped  = test_pedroni(pd, :y, :x; trend=:constant, bandwidth=:auto, lags=2)
r_kao  = test_kao(pd, :y, :x; lags=:auto, bandwidth=:auto)

# Error-correction panel cointegration test with optional CSD-robust bootstrap
r_west = test_westerlund(pd, :y, :x; trend=:constant, lags=1, leads=0, bandwidth=2,
                         n_boot=0, seed=nothing, rng=Random.default_rng())

# Fisher-combined per-unit Johansen rank test
r_fjoh = test_fisher_johansen(pd, :y, :x; trend=:constant, lags=2, combine=:mw)

# Heterogeneous panel Granger non-causality test (Dumitrescu and Hurlin 2012)
r_dh   = test_dh_causality(pd, :cause, :effect; lags=1, n_boot=0,
                           seed=nothing, rng=Random.default_rng())
```

## Quick Start

Test whether log real per-capita consumption (`:lc`) and log real per-capita GDP (`:ly`) are cointegrated across ten OECD economies in Penn World Table 10.01 [feenstra_etal2015](@cite) using Pedroni's seven within- and between-dimension statistics:

```@example panel_cointegration
r_ped = test_pedroni(pd_oecd, :lc, :ly; trend=:constant, lags=2)
report(r_ped)
```

Evaluate error-correction adjustment directly with `test_westerlund` and cross-sectionally robust bootstrap p-values:

```@example panel_cointegration
r_west = test_westerlund(pd_oecd, :lc, :ly; trend=:constant, lags=1, leads=0,
                         n_boot=25, rng=rng)
report(r_west)
```

## Model Specification

Residual-based tests estimate unit-specific or pooled cointegrating regressions ``y_{it} = d_{it}'\delta_i + x_{it}'\beta_i + e_{it}`` and test the resulting residuals ``\hat{e}_{it}`` for a unit root. `test_pedroni` [pedroni1999](@cite), [pedroni2004](@cite) allows heterogeneous slopes ``\beta_i`` and constructs four within-dimension pooled statistics (`panel-v`, `panel-rho`, `panel-PP`, `panel-ADF`) and three between-dimension group-mean statistics (`group-rho`, `group-PP`, `group-ADF`), while `test_kao` [kao1999](@cite) imposes a common slope ``\beta_i = \beta``. To avoid the common-factor restriction implicit in residual tests, `test_westerlund` [westerlund2007](@cite), [persyn_westerlund2008](@cite) tests the speed of error correction ``\alpha_i = 0`` directly in a conditional ECM:

```math
\Delta y_{it} = \delta_i' d_t + \alpha_i \big(y_{i,t-1} - \beta_i' x_{i,t-1}\big) + \sum_{j=1}^{p} \alpha_{ij}\Delta y_{i,t-j} + \sum_{j=-q}^{p} \gamma_{ij}\Delta x_{i,t-j} + \varepsilon_{it}
```

where:
- ``\alpha_i < 0`` represents error correction back toward the long-run equilibrium ``y_{it} = \beta_i' x_{it}``
- Group-mean statistics ``(G_t, G_a)`` test ``H_0\colon \alpha_i = 0\ \forall i`` against ``H_1\colon \alpha_i < 0`` for at least one unit ``i``
- Pooled statistics ``(P_t, P_a)`` test ``H_0\colon \alpha_i = 0\ \forall i`` against the homogeneous alternative ``\alpha_i = \alpha < 0\ \forall i``

For directional predictive testing across heterogeneous units, `test_dh_causality` [dumitrescu_hurlin2012](@cite) averages unit-specific ``\chi^2(p)`` Wald statistics ``W_i`` testing ``H_0\colon \beta_{i1} = \dots = \beta_{ip} = 0`` in ``y_{it} = \alpha_i + \sum_{k=1}^{p}\gamma_{ik} y_{i,t-k} + \sum_{k=1}^{p}\beta_{ik} x_{i,t-k} + \varepsilon_{it}``:

```math
\bar{W} = \frac{1}{N}\sum_{i=1}^{N} W_i, \qquad \bar{Z} = \sqrt{\frac{N}{2p}}(\bar{W} - p), \qquad \tilde{Z} = \sqrt{\frac{N}{2p}\cdot\frac{T - 2p - 5}{T - p - 3}}\left(\frac{T - 2p - 3}{T - 2p - 1}\bar{W} - p\right)
```

where:
- ``\bar{Z} \xrightarrow{d} \mathcal{N}(0, 1)`` is the asymptotic large-``(N, T)`` standardized statistic (right-tailed)
- ``\tilde{Z}`` applies the exact finite-``T`` mean and variance adjustments of [dumitrescu_hurlin2012](@cite), preferred in moderate-``T`` macro panels
- `bootstrap_pvalue` resamples joint cross-sectional time blocks when `n_boot > 0` to accommodate cross-sectional dependence

## Empirical Usage

### Kao Homogeneous-Slope Residual Test

When economic theory implies a shared long-run elasticity across countries (such as a unit consumption-income elasticity across advanced economies), `test_kao` [kao1999](@cite) pools the cointegrating slope ``\beta`` and computes five Dickey–Fuller residual statistics (`DFrho`, `DFt`, `DFrho_star`, `DFt_star`, `ADF`):

```@example panel_cointegration
r_kao = test_kao(pd_oecd, :lc, :ly; lags=1)
report(r_kao)
```

### Fisher-Johansen System Combination

Rather than designating one variable as the left-hand side, `test_fisher_johansen` [maddala_wu1999](@cite), [johansen1991](@cite) executes a per-unit Johansen rank test on every cross-sectional unit and aggregates the resulting trace and maximum-eigenvalue p-values via Maddala–Wu (``-2\sum \ln p_i``) or Choi inverse-normal combination:

```@example panel_cointegration
r_fjoh = test_fisher_johansen(pd_oecd, :lc, :ly; trend=:constant, lags=2, combine=:mw)
report(r_fjoh)
```

### Heterogeneous Granger Non-Causality

Testing whether lagged GDP growth (`:dly`) Granger-causes consumption growth (`:dlc`) across heterogeneous OECD economies via `test_dh_causality` [dumitrescu_hurlin2012](@cite) reports both asymptotic ``\bar{Z}``, finite-``T`` ``\tilde{Z}``, and CSD-robust block-bootstrap p-values:

```@example panel_cointegration
r_dh = test_dh_causality(pd_oecd, :dly, :dlc; lags=1, n_boot=25, rng=rng)
report(r_dh)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:constant` | Deterministic specification (`:none`, `:constant`, or `:trend`) for `test_pedroni`, `test_westerlund`, and `test_fisher_johansen`. |
| `lags` | `Union{Int,Symbol}` | `2` (`test_pedroni`, `test_fisher_johansen`), `:auto` (`test_kao`), `1` (`test_westerlund`, `test_dh_causality`) | Parametric ADF, ECM short-run, VAR, or Granger lag order. |
| `bandwidth` | `Union{Int,Symbol}` | `:auto` (`2` for `test_westerlund`) | Newey–West / Bartlett kernel bandwidth for residual long-run variances (`test_pedroni` separates `bandwidth` from `lags`). |
| `leads` | `Int` | `0` | Lead order ``q`` of ``\Delta x_{it}`` in `test_westerlund`. |
| `combine` | `Symbol` | `:mw` | P-value combination rule in `test_fisher_johansen`: `:mw` (Maddala–Wu ``\chi^2``) or `:choi` (inverse-normal ``Z``). |
| `n_boot` | `Int` | `0` | Bootstrap replications for cross-sectionally robust p-values in `test_westerlund` and `test_dh_causality` (`0` skips bootstrap). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional deterministic integer seed overriding `rng`. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit random number generator for bootstrap replications. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `PedroniResult{T}` | `names::Vector{String}`, `raw::Vector{T}`, `statistics::Vector{T}`, `pvalues::Vector{T}`, `mu::Vector{T}`, `v::Vector{T}`, `trend::Symbol`, `n_regressors::Int`, `bandwidth::Int`, `adf_lags::Int`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `KaoResult{T}` | `names::Vector{String}`, `statistics::Vector{T}`, `pvalues::Vector{T}`, `rho::T`, `t_rho::T`, `t_adf::T`, `sigma_v2::T`, `omega_v2::T`, `lags::Int`, `kernel_lags::Int`, `n_regressors::Int`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `WesterlundResult{T}` | `names::Vector{String}`, `raw::Vector{T}`, `statistics::Vector{T}`, `pvalues::Vector{T}`, `bootstrap_pvalues::Vector{T}`, `trend::Symbol`, `n_regressors::Int`, `lags::Int`, `leads::Int`, `lrwindow::Int`, `bootstrap::Int`, `seed::Int`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `FisherJohansenResult{T}` | `ranks::Vector{Int}`, `trace_statistics::Vector{T}`, `trace_pvalues::Vector{T}`, `max_statistics::Vector{T}`, `max_pvalues::Vector{T}`, `individual_trace_pvalues::Matrix{T}`, `individual_max_pvalues::Matrix{T}`, `combine::Symbol`, `deterministic::Symbol`, `lags::Int`, `rank::Int`, `n_units::Int`, `n_series::Int` | `report`, `pvalue` (`trace_pvalues[1]`), `dof`, `Tables.columntable` |
| `DumitrescuHurlinResult{T}` | `Wbar::T`, `Zbar::T`, `Zbar_pvalue::T`, `Ztilde::T`, `Ztilde_pvalue::T`, `W_i::Vector{T}`, `p::Int`, `N::Int`, `nobs::Int`, `n_skipped::Int`, `bootstrap::Int`, `seed::Int`, `bootstrap_pvalue::T`, `cause::Symbol`, `effect::Symbol` | `report`, `pvalue` (`Ztilde_pvalue`), `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Moment Standardization

In `test_pedroni`, **`panel-v` is right-tailed** (large positive values reject no cointegration), whereas the other six statistics are left-tailed; each raw statistic is standardized via ``(\text{raw} - \mu\sqrt{N})/\sqrt{v}`` using the tabulated Brownian-motion moments of [pedroni1999](@cite) indexed by `(trend, k)`. In `test_westerlund`, all four ECM statistics (`Gt`, `Ga`, `Pt`, `Pa`) are left-tailed and standardized against the moment tables of [westerlund2007](@cite) for ``1 \le k \le 6`` regressors.

### Block-Bootstrap Resampling

`test_dh_causality` automatically skips any cross-sectional unit with effective sample ``T_i \le 2p + 5`` (recording the count in `n_skipped`) so finite-sample moment denominators remain strictly positive [dumitrescu_hurlin2012](@cite). Setting `n_boot > 0` in `test_westerlund` or `test_dh_causality` resamples cross-sectional vectors jointly across time periods, preserving contemporaneous cross-unit dependence under the null.

### Error Diagnostics

- `ArgumentError`: raised for missing variable names in `PanelData`, unsupported `trend` or `combine` symbols, `lags < 0` or `leads < 0`, regressor count outside tabulated bounds (`k > 6` in `test_westerlund`), `cause == effect` in `test_dh_causality`, or panels with too few valid units or periods.
- `SingularSystemError <: MacroModelError`: raised when unit-level cointegrating or Johansen regressions encounter collinear columns.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Unit Root Tests](@ref panel_unit_root), [Panel Regression Diagnostics](@ref panel_dependence_diagnostics), [System Cointegration Tests](@ref johansen_cointegration), [Single-Equation Cointegration Tests](@ref residual_cointegration), [Pooled Mean Group Models](@ref pooled_mean_group), [Hypothesis Testing API](@ref api_teststat).

# [Panel Unit Root Tests](@id panel_unit_root)

Pooling time-series observations across countries, regions, or firms substantially raises power over univariate unit-root tests, but cross-sectional dependence induced by common macroeconomic shocks can severely distort first-generation procedures. This page documents first-generation panel unit-root and stationarity tests (`test_llc`, `test_ips`, `test_breitung`, `test_fisher_panel`, `test_hadri`), second-generation cross-sectionally robust tests (`test_pesaran_cips`, `test_panic`, `test_moon_perron`), and the unified eight-test battery (`panel_unit_root_summary`).

```@setup panel_unit_root
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202641)

# Penn World Table 10.01 balanced OECD panel: 12 countries over 1960..2019 (T = 60, N = 12)
pwt = load_example(:pwt)
oecd_codes = ["AUS", "AUT", "BEL", "CAN", "CHE", "DEU",
              "DNK", "ESP", "FIN", "FRA", "GBR", "JPN"]
T_p, N_p = 60, length(oecd_codes)
X_gdp_lvl = Matrix{Float64}(undef, T_p, N_p)
for (j, code) in enumerate(oecd_codes)
    g = group_data(pwt, code)
    rgdp = to_vector(g, "rgdpna")[11:70]
    pop  = to_vector(g, "pop")[11:70]
    l_pc = log.(rgdp ./ pop)
    X_gdp_lvl[:, j] = 100.0 .* (l_pc .- mean(l_pc))
end
X_gdp_gr = diff(X_gdp_lvl; dims=1)
```

## Syntax

```julia
# First-generation panel unit-root and stationarity tests (AbstractMatrix or PanelData)
r_llc  = test_llc(X; trend=:constant, lags=:auto, max_lags=nothing, criterion=:aic, cs_demean=false)
r_ips  = test_ips(X; trend=:constant, lags=:auto, max_lags=nothing, criterion=:aic, cs_demean=false)
r_br   = test_breitung(X; trend=:constant, lags=0, cs_demean=false)
r_fish = test_fisher_panel(X; base=:adf, combine=:mw, lags=:auto, trend=:constant, cs_demean=false)
r_had  = test_hadri(X; trend=:constant, hetero=true, cs_demean=false)

# Second-generation CSD-robust tests and unified eight-test battery
r_cips = test_pesaran_cips(X; lags=:auto, trend=:constant)
r_pan  = test_panic(X; r=:auto, method=:pooled)
r_mp   = test_moon_perron(X; r=:auto)
s_pur  = panel_unit_root_summary(X; r=:auto, lags=:auto)
```

## Quick Start

Test OECD log real GDP per capita (`X_gdp_lvl` from Penn World Table 10.01 [feenstra_etal2015](@cite)) using Pesaran's cross-sectionally augmented CIPS test:

```@example panel_unit_root
r_cips_lvl = test_pesaran_cips(X_gdp_lvl; lags=1, trend=:trend)
report(r_cips_lvl)
```

Verify that annual real GDP per capita growth rates (`X_gdp_gr`) reject the unit-root null under the same second-generation CIPS test:

```@example panel_unit_root
r_cips_gr = test_pesaran_cips(X_gdp_gr; lags=1, trend=:constant)
report(r_cips_gr)
```

Run the unified eight-test battery on growth rates with `panel_unit_root_summary`:

```@example panel_unit_root
s_pur = panel_unit_root_summary(X_gdp_gr; r=1, lags=1)
report(s_pur)
```

## Model Specification

First-generation procedures assume cross-sectional independence across units ``i = 1, \dots, N``. `test_llc` [levin_lin_chu2002](@cite) and `test_breitung` [breitung2000](@cite) test a common autoregressive root ``H_0\colon \rho_i = 1`` against a homogeneous stationary alternative ``\rho_i = \rho < 1``, whereas `test_ips` [im_pesaran_shin2003](@cite) and `test_fisher_panel` [maddala_wu1999](@cite), [choi2001](@cite) allow heterogeneous unit-specific roots ``\rho_i < 1`` for a nonzero fraction of units. `test_hadri` [hadri2000](@cite) reverses the null to panel stationarity (right-tailed):

```math
W_{\bar{t}} = \frac{\sqrt{N}\big(\bar{t} - \frac{1}{N}\sum_{i=1}^{N}\mathbb{E}[t_{iT}]\big)}{\sqrt{\frac{1}{N}\sum_{i=1}^{N}\operatorname{Var}[t_{iT}]}}, \qquad P = -2\sum_{i=1}^{N}\ln p_i \sim \chi^2(2N), \qquad Z_{\text{Hadri}} = \frac{\sqrt{N}(\overline{\text{LM}} - \xi)}{\zeta}
```

where:
- ``\bar{t} = N^{-1}\sum_{i=1}^{N} t_i`` averages unit-specific ADF ``t``-statistics standardized by the finite-sample moments of [im_pesaran_shin2003](@cite)
- ``p_i`` denotes the unit-``i`` ADF or PP p-value combined in `test_fisher_panel` (`:mw` inverse chi-squared ``P``, `:choi` inverse normal ``Z``, `:logit` ``L^*``, `:pm` modified ``P_m``)
- ``\overline{\text{LM}} = N^{-1}\sum_{i=1}^{N}\text{LM}_i`` averages unit KPSS-type stationarity statistics standardized by ``(\xi, \zeta)`` in `test_hadri`

When common global shocks induce cross-sectional dependence, second-generation procedures model a common factor structure ``y_{it} = d_{it}'\beta_i + \lambda_i' F_t + e_{it}``. `test_pesaran_cips` [pesaran2007](@cite) proxies unobserved factors using cross-sectional averages ``\bar{y}_t``, `test_panic` [bai_ng2004](@cite), [bai_ng2010](@cite) tests common factors and idiosyncratic components separately, and `test_moon_perron` [moon_perron2004](@cite) projects out estimated factors before pooling modified ``t``-statistics:

```math
\Delta y_{it} = d_{it}'\beta_i + b_i y_{i,t-1} + c_i \bar{y}_{t-1} + \sum_{j=0}^{p} d_{ij} \Delta\bar{y}_{t-j} + \sum_{j=1}^{p} \delta_{ij} \Delta y_{i,t-j} + \varepsilon_{it}, \qquad \text{CIPS} = \frac{1}{N}\sum_{i=1}^{N} t_i^*
```

where:
- ``\bar{y}_t = N^{-1}\sum_{i=1}^{N} y_{it}`` is the cross-sectional average at period ``t``
- ``t_i^*`` is the truncated individual cross-sectionally augmented Dickey–Fuller (CADF) ``t``-ratio on ``b_i``
- `CIPS` is compared against the tabulated finite-``(N, T)`` critical values of [pesaran2007](@cite)

## Empirical Usage

### First-Generation Unit Root Tests

For stationary OECD per-capita growth rates `X_gdp_gr`, homogeneous (`test_llc`, `test_breitung`) and heterogeneous (`test_ips`, `test_fisher_panel`) unit-root tests reject the panel unit root cleanly, whereas the reverse-null `test_hadri` test evaluates whether every unit is stationary:

```@example panel_unit_root
r_llc = test_llc(X_gdp_gr; trend=:constant, lags=1)
report(r_llc)
```

```@example panel_unit_root
r_ips = test_ips(X_gdp_gr; trend=:constant, lags=1)
report(r_ips)
```

```@example panel_unit_root
r_fish = test_fisher_panel(X_gdp_gr; base=:adf, combine=:mw, lags=1, trend=:constant)
report(r_fish)
```

```@example panel_unit_root
r_br = test_breitung(X_gdp_gr; trend=:constant, lags=0)
report(r_br)
```

```@example panel_unit_root
r_had = test_hadri(X_gdp_gr; trend=:constant, hetero=true)
report(r_had)
```

### PANIC Factor Decomposition

In macroeconomic country panels, nonstationarity can originate in global productivity trends ``F_t``, country-specific idiosyncratic shocks ``e_{it}``, or both. `test_panic` [bai_ng2004](@cite) separates these two sources by applying principal components to first-differenced data ``\Delta X`` and testing the recumulated common factors and defactored residuals independently:

```@example panel_unit_root
r_pan = test_panic(X_gdp_lvl; r=1, method=:pooled)
report(r_pan)
```

### Moon-Perron Defactored Pooled Test

`test_moon_perron` [moon_perron2004](@cite) eliminates common factor loadings via the orthogonal projection matrix ``Q_\perp`` and constructs two bias-corrected standard-normal pooled statistics (`t_a_statistic`, `t_b_statistic`) on the defactored panel:

```@example panel_unit_root
r_mp = test_moon_perron(X_gdp_lvl; r=1)
report(r_mp)
```

Both `test_pesaran_cips` and `test_panic` confirm that log real GDP per capita across OECD economies is nonstationary in levels, while annual growth rates are stationary across the panel.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:constant` | Deterministic terms: `:none`, `:constant`, or `:trend` (`:constant` or `:trend` for `test_ips` and `test_hadri`). |
| `lags` | `Union{Int,Symbol}` | `:auto` (`0` for `test_breitung`) | Per-unit augmentation lag order, or `:auto` IC/rule-of-thumb selection. |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Ceiling for automatic lag selection in `test_llc` and `test_ips`. |
| `criterion` | `Symbol` | `:aic` | Information criterion (`:aic`, `:bic`, `:hqic`) for `:auto` lag selection in `test_llc` and `test_ips`. |
| `cs_demean` | `Bool` | `false` | Subtract cross-sectional means prior to first-generation tests (prefer CIPS, PANIC, or Moon–Perron under genuine factor dependence). |
| `base` | `Symbol` | `:adf` | Per-unit statistic combined in `test_fisher_panel`: `:adf` or `:pp`. |
| `combine` | `Symbol` | `:mw` | P-value combination rule in `test_fisher_panel`: `:mw`, `:choi`, `:logit`, or `:pm`. |
| `hetero` | `Bool` | `true` | Allow unit-specific variance ``\hat{\sigma}_i^2`` (`true`) versus pooled variance (`false`) in `test_hadri`. |
| `r` | `Union{Int,Symbol}` | `:auto` | Number of common factors in `test_panic`, `test_moon_perron`, and `panel_unit_root_summary` (`:auto` selects via Bai–Ng ``\text{IC}_2`` on ``\Delta X``). |
| `method` | `Symbol` | `:pooled` | Idiosyncratic testing mode in `test_panic`: `:pooled` or `:individual`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `LLCResult{T}` | `statistic::T`, `pvalue::T`, `t_unadjusted::T`, `delta::T`, `S_N::T`, `mu_star::T`, `sigma_star::T`, `T_tilde::T`, `lags::Vector{Int}`, `deterministic::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `IPSResult{T}` | `statistic::T`, `pvalue::T`, `tbar::T`, `individual_t::Vector{T}`, `E_mean::T`, `V_mean::T`, `lags::Vector{Int}`, `deterministic::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `BreitungPanelResult{T}` | `statistic::T`, `pvalue::T`, `lags::Int`, `deterministic::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `FisherPanelResult{T}` | `statistic::T`, `pvalue::T`, `P::T`, `P_pvalue::T`, `Z::T`, `Z_pvalue::T`, `Lstar::T`, `Lstar_pvalue::T`, `Pm::T`, `Pm_pvalue::T`, `individual_pvalues::Vector{T}`, `base::Symbol`, `combine::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `HadriResult{T}` | `statistic::T`, `pvalue::T`, `LM::T`, `xi::T`, `zeta::T`, `hetero::Bool`, `deterministic::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PesaranCIPSResult{T}` | `cips_statistic::T`, `pvalue::T`, `individual_cadf_stats::Vector{T}`, `critical_values::Dict{Int,T}`, `lags::Int`, `deterministic::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PANICResult{T}` | `factor_adf_stats::Vector{T}`, `factor_adf_pvalues::Vector{T}`, `pooled_statistic::T`, `pooled_pvalue::T`, `individual_stats::Vector{T}`, `individual_pvalues::Vector{T}`, `n_factors::Int`, `method::Symbol`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `MoonPerronResult{T}` | `t_a_statistic::T`, `t_b_statistic::T`, `pvalue_a::T`, `pvalue_b::T`, `n_factors::Int`, `nobs::Int`, `n_units::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PanelUnitRootSummary` | `panic`, `cips`, `moon_perron`, `llc`, `ips`, `breitung`, `fisher`, `hadri`, `errors` | `report`, `show` |

## Methodology

### Differenced Principal Components

Because nonstationary common factors can produce inconsistent level-PCA estimates, both `test_panic` [bai_ng2004](@cite), [bai_ng2010](@cite) and `test_moon_perron` [moon_perron2004](@cite) extract common factors from unscaled first differences ``\Delta X`` and then recumulate or orthogonally project the levels. This guarantees consistent factor-space separation regardless of whether idiosyncratic errors are ``I(0)`` or ``I(1)``.

### CADF Truncation Bounds

In `test_pesaran_cips`, extreme individual CADF ``t``-statistics are truncated symmetrically at ``\pm 6.19`` before cross-sectional averaging so finite-sample outliers do not distort the CIPS average, and p-values interpolate Pesaran's finite-``(N, T)`` critical-value surfaces [pesaran2007](@cite). Every test accepts either a `T × N` numeric matrix or a single-variable `PanelData` container.

### Error Diagnostics

- `ArgumentError`: raised for invalid `trend`, `criterion`, `base`, `combine`, or `method` tokens, non-positive factor count `r`, negative lag orders, non-finite observations, constant unit columns, or insufficient panel dimensions (`T` or `N` below test minimums).
- `SingularSystemError <: MacroModelError`: raised when unit-level ADF or CADF design matrices are rank deficient.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Classical Unit Root Tests](@ref classical_unit_root), [Panel Cointegration Tests](@ref panel_cointegration), [Panel Regression Diagnostics](@ref panel_dependence_diagnostics), [Panel Data Containers](@ref panel_data), [Hypothesis Testing API](@ref api_teststat).

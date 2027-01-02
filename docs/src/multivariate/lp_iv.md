# [Instrumental Variable Local Projections](@id lp_iv)

Instrumental Variable Local Projections (LP-IV) identify causal dynamic impulse responses directly by horizon-wise two-stage least squares when the policy or impulse variable is endogenous and an external instrument ``Z_t`` is available [stock_watson2018](@cite). In `MacroEconometricModels.jl`, [`estimate_lp_iv`](@ref) pairs 2SLS local projections with HAR-robust Montiel Olea–Pflueger effective first-stage ``F`` diagnostics ([`montiel_olea_pflueger_f`](@ref)), weak-IV-robust Anderson–Rubin confidence bands ([`lp_iv_ar_band`](@ref)), and Sargan overidentification testing ([`test_sargan`](@ref)).

## Syntax

```julia
# Horizon-by-horizon 2SLS local projection
lp_iv = estimate_lp_iv(Y, shock_var, instruments, horizon;
                       lags=4, response_vars=collect(1:size(Y, 2)),
                       cov_type=:newey_west, bandwidth=0,
                       varnames=["y$i" for i in 1:size(Y, 2)])

# Impulse responses and weak-instrument-robust inference
ir    = irf(lp_iv; conf_level=0.68)
mop   = montiel_olea_pflueger_f(lp_iv; tau=0.10, bandwidth=0)
ar_b  = lp_iv_ar_band(lp_iv; conf_level=0.68, n_grid=401, span=20,
                      bandwidth=0, responses=nothing)
wk    = test_weak_instruments(lp_iv; threshold=nothing, cv_type=nothing,
                              max_bias=0.10, max_size=0.10)
sg    = test_sargan(lp_iv, h)
```

## Quick Start

Estimate quarterly US monetary LP-IV responses to the federal funds rate (`shock_var = 3`) instrumented by the Romer–Romer narrative policy shock series (`rr`) over 1969Q1–2007Q4 [romer_romer2004](@cite), [wieland_yang2020](@cite), and evaluate the HAR-robust Montiel Olea–Pflueger effective first-stage ``F`` statistic against the 10% worst-case relative-bias threshold:

```@example lp_iv_ex
using MacroEconometricModels

mp = load_example(:mp_shocks)
# Slice the contiguous published Romer-Romer window (1969Q1-2007Q4, rows 37:192)
win = 37:192
Y_mp = mp.data[win, 1:4]
Z_rr = reshape(mp.data[win, 5], :, 1)
var_names = ["ygap", "infl", "ffr", "lpcom"]

lp_iv = estimate_lp_iv(Y_mp, 3, Z_rr, 8; lags=4, varnames=var_names)
report(lp_iv)

mop = montiel_olea_pflueger_f(lp_iv; tau=0.10)
report(mop)
```

## Model Specification

Let ``x_t = y_{t,\text{shock}}`` be an endogenous policy indicator and ``Z_t \in \mathbb{R}^{k_z}`` an external instrument satisfying relevance ``\mathbb{E}[Z_t \varepsilon_{1,t}] \ne 0`` and contemporaneous plus lead-lag exogeneity ``\mathbb{E}[Z_t \varepsilon_{j,t+s}] = 0`` for all non-target shocks ``j \ne 1`` and horizons ``s`` [stock_watson2018](@cite). At each horizon ``h = 0, 1, \dots, H``, LP-IV estimates a two-stage least squares projection with predetermined controls ``W_t = [1, y_{t-1}', \dots, y_{t-p}']'``:

```math
\begin{aligned}
x_t &= \pi_h' Z_t + \delta_h' W_t + v_t \\
y_{t+h} &= \beta_h \, \hat{x}_{t,h} + \Gamma_h \, W_t + u_{t+h}, \qquad t = p + 1, \dots, T - h
\end{aligned}
```

where:
- ``\hat{x}_{t,h}`` is the horizon-``h`` first-stage projection of ``x_t`` onto ``[Z_t, W_t]`` over the active sample ``t = p + 1, \dots, T - h``,
- ``\beta_h \in \mathbb{R}^{n_{\text{resp}}}`` identifies the dynamic causal effect of a unit-normalized structural shock (``\beta_{0,\text{shock}} = 1`` by construction),
- ``u_{t+h}`` is a serially correlated structural forecast error estimated with horizon-aware Newey–West HAC weights ``m_h = \max(\hat{m}_{\text{Andrews}}, h + 1)`` [newey_west1987](@cite).

## Empirical Usage

### Monetary Policy Identification with Narrative Shocks

The bundled `:mp_shocks` dataset from [mckay_wolf2023](@citet) stores `NaN` outside each shock series' published coverage window (because zero is a genuine shock realization, not missing data). Slicing rows `37:192` yields 156 contiguous quarterly observations spanning 1969Q1–2007Q4 with complete observations on `ygap`, `infl`, `ffr`, `lpcom`, and the Wieland–Yang update of the Romer–Romer narrative shock `rr` [wieland_yang2020](@cite).

```@example lp_iv_ex
ir_iv = irf(lp_iv; conf_level=0.68)
report(ir_iv)
```

Under unit-effect normalization on `ffr`, impact on the policy rate equals `1.0` percentage point, followed by a contraction in the output gap (`ygap`) over quarters two through eight.

### Anderson–Rubin Weak-Instrument Bands

Standard 2SLS Wald confidence intervals undercover severely when external instruments are weak [staiger_stock1997](@cite). Evaluating [`lp_iv_ar_band`](@ref) inverts the horizon-wise HAR-robust Anderson–Rubin test [anderson_rubin1949](@cite) over a fine parameter grid, delivering size-correct confidence sets regardless of instrument strength and explicitly flagging unbounded or disjoint confidence sets.

```@example lp_iv_ex
ar_band = lp_iv_ar_band(lp_iv; conf_level=0.68, n_grid=121, responses=[1, 2])
fig_ar = plot_result(ar_band)
report(ar_band)
```

![Weak-instrument-robust Anderson-Rubin confidence band across horizons](../assets/plots/anderson_rubin_ci.svg)
![Weak-instrument-robust Anderson-Rubin confidence band across horizons (dark)](../assets/plots/anderson_rubin_ci_dark.svg)

At `h = 0` for the own-shock variable, unit-effect normalization fixes the impact coefficient identically at unity; for all response variables (`ygap`, `infl`), the Anderson–Rubin bands remain bounded across horizons and closely track the 2SLS Wald intervals when the effective first-stage ``F`` statistic is well above the Montiel Olea–Pflueger critical value.

### Overidentification Testing with Multiple Instruments

When ``k_z > 1`` instruments are available—such as combining the Romer–Romer narrative shock `rr` with the Aruoba–Drechsel textual shock `ad` over their overlapping 1982Q4–2007Q4 sample (`rows 92:192`)—[`test_sargan`](@ref) computes the Frisch–Waugh partialled Sargan ``J`` overidentification test at any horizon ``h``, while [`test_weak_instruments`](@ref) screens first-stage ``F`` values across all horizons against a user-specified `threshold`.

```@example lp_iv_ex
win_multi = 92:192
Y_multi = mp.data[win_multi, 1:4]
Z_multi = mp.data[win_multi, [5, 7]]
lp_iv2 = estimate_lp_iv(Y_multi, 3, Z_multi, 4; lags=2, varnames=var_names)
report(lp_iv2)
report(montiel_olea_pflueger_f(lp_iv2; tau=0.10))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `4` | Number of lagged system control blocks ``y_{t-1}, \dots, y_{t-\text{lags}}``. |
| `response_vars` | `Vector{Int}` | `collect(1:size(Y, 2))` | Column indices of response variables to project. |
| `cov_type` | `Symbol` | `:newey_west` | Second-stage covariance estimator (`:newey_west`, `:white`, or `:driscoll_kraay`). |
| `bandwidth` | `Int` | `0` | Fixed HAC lag truncation (`0` selects horizon-aware `max(optimal_bandwidth_andrews, h + 1)`). |
| `varnames` | `Vector{String}` | `["y$i" for i in 1:size(Y, 2)]` | Variable names attached to tables and plots. |
| `conf_level` | `Real` | `0.68` | Nominal confidence level for `irf` and `lp_iv_ar_band` (`DEFAULT_CI_MACRO`). |
| `tau` | `Real` | `0.10` | Worst-case 2SLS relative-bias tolerance in `montiel_olea_pflueger_f` (`0.05`, `0.10`, `0.20`, `0.30`). |
| `n_grid` | `Int` | `401` | Grid resolution per `(horizon, response)` cell for Anderson–Rubin test inversion. |
| `span` | `Real` | `20` | Half-width of the Anderson–Rubin search grid measured in 2SLS standard errors. |
| `responses` | `Union{Nothing,Vector{Int}}` | `nothing` | Subset of response columns to invert in `lp_iv_ar_band` (`nothing` inverts all). |
| `threshold` | `Union{Nothing,Real}` | `nothing` | Fallback or rule-of-thumb first-stage ``F`` threshold in `test_weak_instruments` (defaults to `10.0` when `cv_type` is supplied or on vector input; passing `threshold` alone on `LPIVModel` selects `:staiger_stock`). |
| `cv_type` | `Union{Nothing,Symbol}` | `nothing` | Critical-value rule in `test_weak_instruments`: `:staiger_stock`, `:stock_yogo_size`, `:stock_yogo_bias`, or `:mop_effective` (defaults to `:stock_yogo_size` on `LPIVModel` when `threshold === nothing`). |
| `max_bias` | `Real` | `0.10` | Maximal 2SLS relative bias for `cv_type=:stock_yogo_bias` (`0.05`, `0.10`, `0.20`, `0.30`). |
| `max_size` | `Real` | `0.10` | Maximal 5% 2SLS Wald size distortion for `cv_type=:stock_yogo_size` (`0.10`, `0.15`, `0.20`, `0.25`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `LPIVModel{T}` | `Y`, `shock_var`, `response_vars`, `instruments`, `horizon`, `lags`, `B`, `residuals`, `vcov`, `first_stage_F`, `first_stage_coef`, `T_eff`, `cov_estimator`, `varnames` | `report`, `irf`, `montiel_olea_pflueger_f`, `lp_iv_ar_band`, `test_weak_instruments`, `test_sargan`, `coef`, `residuals`, `predict`, `nobs`, `n_instruments` |
| `MontielOleaPfluegerF{T}` | `f_effective`, `critical_value`, `tau`, `weak`, `n_instruments`, `bandwidth`, `f_naive` | `report` |
| `LPIVARBand{T}` | `lower`, `upper`, `sets`, `bounded`, `is_empty`, `wald_lower`, `wald_upper`, `point`, `bandwidths`, `horizon`, `level`, `critical_value`, `df1`, `response_names`, `shock_name` | `report` |

## Methodology

At each horizon ``h``, `estimate_lp_iv` runs the first-stage OLS projection on the exact horizon-``h`` active window ``[p + 1, T - h]`` and evaluates second-stage 2SLS residuals using actual (not fitted) ``x_t`` inside the sandwich variance matrix [jorda2005](@cite), [stock_watson2018](@cite).

For weak-instrument diagnostics, `test_weak_instruments` distinguishes the heuristic ``F = 10`` benchmark of [staiger_stock1997](@cite) (`:staiger_stock`), the conditionally homoskedastic 2SLS relative-bias and 5%-Wald-size-distortion critical-value tables of [stock_yogo2005](@cite) Tables 5.1 and 5.2 (`stock_yogo_bias_cv`, `stock_yogo_size_cv`), and the heteroskedasticity- and autocorrelation-robust effective ``F`` of [montiel_olea_pflueger2013](@cite) (`effective_F`, `mop_cv_10pct`, reducing to the robust Wald first-stage ``F`` when ``k_z = 1``). Standalone `montiel_olea_pflueger_f` computes the effective ``F_{\text{eff}} = \hat{\pi}' (\tilde{Z}' \tilde{Z}) \hat{\pi} / \mathrm{tr}(\hat{W}_2)`` alongside Patnaik two-moment noncentral-``\chi^2`` critical values for worst-case relative bias `tau`. In `lp_iv_ar_band`, each candidate value ``\beta_0`` forms the null-restricted outcome ``y_{t+h} - \beta_0 x_t``, partials out controls ``W_t``, and tests ``H_0: \gamma(\beta_0) = 0`` in the reduced-form projection onto ``\tilde{Z}_t`` with horizon-scaled HAC covariance; cells touching either edge of the `±span` SE grid are flagged as `bounded = false`.

### Error Diagnostics

- `SpecificationError`: thrown when `T_obs <= lags + horizon + 1`.
- `IdentificationError`: thrown when `instruments` has zero columns.
- `DimensionMismatch`: thrown when `size(instruments, 1) != size(Y, 1)`.
- `ArgumentError`: thrown when `Y` or `instruments` contains `NaN` or `Inf`, `tau` is unsupported, or `h` is out of bounds in `test_sargan`.
- Weak-instrument warning: emitted automatically by `estimate_lp_iv` when any horizon exhibits first-stage ``F < 10``, directing the user to [`montiel_olea_pflueger_f`](@ref) and [`lp_iv_ar_band`](@ref).

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Local Projections](@ref lp_standard), [Proxy SVAR](@ref svar_proxy), [State-Dependent Local Projections](@ref lp_state_dependent), [Smooth Local Projections](@ref lp_smooth), [Structural Local Projections](@ref lp_structural), [Multivariate Time Series API](@ref api_multivariate).

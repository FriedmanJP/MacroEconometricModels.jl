# [State-Dependent Local Projections](@id lp_state_dependent)

State-Dependent Local Projections allow dynamic impulse responses to vary smoothly across macroeconomic regimes—such as expansions versus recessions or high-stress versus tranquil financial conditions—by interacting the local projection regressor block with a predetermined logistic transition function [auerbach_gorodnichenko2012](@cite). In `MacroEconometricModels.jl`, [`estimate_state_lp`](@ref) estimates regime-specific responses with fixed or nonlinear-least-squares transition parameters ([`estimate_transition_params`](@ref)) and pairs them with [`irf`](@ref) and formal regime-equality testing ([`test_regime_difference`](@ref)).

## Syntax

```julia
# Estimate smooth-transition state-dependent local projections
st_lp = estimate_state_lp(Y, shock_var, state_var, horizon;
                          gamma=:estimate, threshold=:estimate,
                          lags=4, response_vars=collect(1:size(Y, 2)),
                          cov_type=:newey_west, bandwidth=0,
                          varnames=["y$i" for i in 1:size(Y, 2)])

# Estimate transition parameters (gamma, threshold) separately via NLLS
tr = estimate_transition_params(Y, shock_var, state_var;
                                method=:nlls, gamma_init=1.5, lags=4,
                                c_init=:median)

# Extract regime-specific IRFs and test equality across regimes
st_ir = irf(st_lp, horizon; regime=:both, conf_level=0.68)
diff  = test_regime_difference(st_lp; h=nothing)
```

## Quick Start

```@setup lp_state
using MacroEconometricModels, LinearAlgebra, Random, Statistics

mp = load_example(:mp_shocks)
mp_sub = mp["1969Q1" => "2007Q4", ["ygap", "infl", "ffr"]]
Y_us = to_matrix(mp_sub)
var_names = ["ygap", "infl", "ffr"]
# Standardized output gap acts as the business-cycle state variable
z_gap = (Y_us[:, 1] .- mean(Y_us[:, 1])) ./ std(Y_us[:, 1])

# Balanced full sample (1969Q1 to 2015Q3, T = 187) for NLLS transition estimation
mp_bal = extract_balanced(mp[:, ["ygap", "infl", "ffr"]])
Y_bal = to_matrix(mp_bal)
z_bal = (Y_bal[:, 1] .- mean(Y_bal[:, 1])) ./ std(Y_bal[:, 1])
```

Estimate expansion- and recession-regime responses of the quarterly US output gap, inflation, and federal funds rate to a federal funds rate innovation using a fixed logistic curvature ``\gamma = 1.5`` centered at zero slack:

```@example lp_state
st_us = estimate_state_lp(Y_us, 3, z_gap, 8;
                          gamma=1.5, threshold=0.0, lags=2,
                          varnames=var_names)
report(st_us)
```

Inspect the calibrated smooth-transition weighting function ``F(z_{t-1})``:

```@example lp_state
report(st_us.state)
```

## Model Specification

Following [auerbach_gorodnichenko2012](@citet) and smooth-transition autoregression [terasvirta1994](@cite), let ``z_t`` denote an observable business-cycle state indicator and ``F(z_{t-1}) \in (0, 1)`` denote the logistic transition weight evaluated at the **one-period-lagged** state ``z_{t-1}`` to prevent contemporaneous feedback from the date-``t`` shock into the regime assignment. At each horizon ``h = 0, 1, \dots, H``:

```math
\begin{aligned}
y_{t+h} &= F(z_{t-1})\!\left(\alpha_h^E + \beta_h^E x_t + \sum_{\ell=1}^{p} \Gamma_{h,\ell}^E y_{t-\ell}\right) \\
        &\quad + \bigl(1 - F(z_{t-1})\bigr)\!\left(\alpha_h^R + \beta_h^R x_t + \sum_{\ell=1}^{p} \Gamma_{h,\ell}^R y_{t-\ell}\right) + u_{t+h}
\end{aligned}
```

```math
F(z_{t-1}) = \frac{1}{1 + \exp\bigl(-\gamma (z_{t-1} - c)\bigr)}, \qquad \gamma > 0
```

where:
- ``x_t = y_{t,\text{shock}}`` is the contemporaneous impulse variable and ``y_{t-\ell}`` are predetermined lag controls,
- ``\gamma > 0`` governs transition sharpness (larger ``\gamma`` approaches a sharp threshold indicator ``\mathbf{1}\{z_{t-1} > c\}``),
- ``c`` is the regime threshold separating expansionary states (``F(z_{t-1}) \to 1``) from recessionary or slack states (``F(z_{t-1}) \to 0``),
- ``\beta_h^E`` and ``\beta_h^R`` are the ``h``-step expansion and recession impulse responses, estimated jointly in one interacted regression so their cross-regime covariance enters `vcov_diff` directly.

## Empirical Usage

### Fixed-Parameter Business-Cycle Regimes

In empirical macroeconomics, researchers frequently calibrate ``\gamma`` (for instance ``\gamma = 1.5`` on a standardized moving average of output growth or the output gap) so that the economy spends roughly 20–30 percent of quarters in deep slack while preserving smooth local variation around zero [auerbach_gorodnichenko2012](@cite). Calling `report(st_us)` prints both the expansion and recession impulse response tables alongside the fraction of observations weighted toward expansion.

![State-dependent local projection impulse responses across expansion and recession regimes](../assets/plots/state_lp.svg)
![State-dependent local projection impulse responses across expansion and recession regimes (dark)](../assets/plots/state_lp_dark.svg)

### Data-Driven Transition Estimation

When the transition sharpness ``\gamma`` or regime cutoff ``c`` is unknown a priori, leaving `gamma=:estimate` and `threshold=:estimate` invokes nonlinear least squares ([`estimate_transition_params`](@ref)) to minimize the horizon-zero residual sum of squares before estimating the horizon-by-horizon interacted projections on the postwar US monetary panel:

```@example lp_state
st_nlls = estimate_state_lp(Y_bal, 3, z_bal, 8;
                            gamma=:estimate, threshold=:estimate, lags=1,
                            varnames=var_names)
report(st_nlls)
```

Passing `threshold=:median` or `threshold=:mean` anchors ``c`` to the sample median or mean of `state_var` while keeping ``\gamma`` fixed or estimated freely.

### Regime Difference Inference

Extracting individual regime paths via `irf(st_nlls; regime=:both)` returns expansion, recession, and difference point estimates with analytical HAC confidence bands derived from the joint interacted regression covariance matrix. Calling [`test_regime_difference`](@ref) evaluates Wald ``t``-statistics and two-sided ``p``-values for ``H_0: \beta_h^E = \beta_h^R`` at a single horizon `h` or across all horizons `0:H` simultaneously.

```@example lp_state
st_med = estimate_state_lp(Y_us, 3, z_gap, 8;
                           gamma=3.0, threshold=:median, lags=2,
                           varnames=var_names)
report(st_med.state)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `gamma` | `Union{Real,Symbol}` | `:estimate` | Logistic smoothness parameter ``\gamma > 0`` (`:estimate` runs NLLS, or pass a positive scalar). |
| `threshold` | `Union{Real,Symbol}` | `:estimate` | Regime threshold ``c`` (`:estimate`, `:median`, `:mean`, or a numeric scalar). |
| `lags` | `Int` | `4` | Number of lagged system control blocks ``y_{t-1}, \dots, y_{t-\text{lags}}``. |
| `response_vars` | `Vector{Int}` | `collect(1:size(Y, 2))` | Column indices of response variables to project. |
| `cov_type` | `Symbol` | `:newey_west` | Covariance estimator: `:newey_west`, `:white`, or `:driscoll_kraay`. |
| `bandwidth` | `Int` | `0` | Fixed HAC lag truncation (`0` selects horizon-aware `max(optimal_bandwidth_andrews, h + 1)`). |
| `varnames` | `Vector{String}` | `["y$i" for i in 1:size(Y, 2)]` | Variable names attached to reporting tables and plots. |
| `method` | `Symbol` | `:nlls` | Estimation method in `estimate_transition_params` (`:nlls`). |
| `gamma_init` | `Real` | `1.5` | Starting curvature for NLLS optimization in `estimate_transition_params`. |
| `c_init` | `Union{Real,Symbol}` | `:median` | Starting threshold (`:median`, `:mean`, or scalar) for NLLS optimization. |
| `regime` | `Symbol` | `:both` | Regime selector in `irf(::StateLPModel)`: `:both`, `:expansion`, `:recession`, or `:difference`. |
| `conf_level` | `Real` | `0.68` | Nominal interval coverage in `irf(::StateLPModel)` (`DEFAULT_CI_MACRO`). |
| `h` | `Union{Int,Nothing}` | `nothing` | Target horizon in `test_regime_difference` (`nothing` tests all horizons `0:H`). |

## Stored Results

| Result Type | Key Fields | Accessors and Post-Estimation Verbs |
|---|---|---|
| `StateLPModel{T}` | `Y`, `shock_var`, `response_vars`, `horizon`, `lags`, `state`, `B_expansion`, `B_recession`, `residuals`, `vcov_expansion`, `vcov_recession`, `vcov_diff`, `T_eff`, `cov_estimator`, `varnames` | `report`, `irf`, `test_regime_difference`, `residuals`, `predict`, `nobs`, `plot_result` |
| `StateTransition{T}` | `state_var`, `gamma`, `threshold`, `method`, `F_values` | `report` |

## Methodology

At each horizon ``h``, the full regressor block ``X_h = [1, x_t, y_{t-1}', \dots, y_{t-p}']`` is interacted with ``F_{t-1}`` and ``(1 - F_{t-1})`` to form the stacked ``T_h \times 2k`` design matrix ``[F_{t-1} \odot X_h,\; (1 - F_{t-1}) \odot X_h]`` [jorda2005](@cite), [auerbach_gorodnichenko2012](@cite). Estimating both regimes jointly via OLS yields the full block HAC covariance matrix ``\hat{V}_h`` [newey_west1987](@cite), [andrews1991](@cite):

```math
\widehat{\mathrm{Var}}(\hat{\beta}_h^E - \hat{\beta}_h^R)
= \hat{V}_h^{EE} + \hat{V}_h^{RR} - \hat{V}_h^{ER} - \hat{V}_h^{RE}
```

where:
- ``\hat{V}_h^{EE}`` and ``\hat{V}_h^{RR}`` are the diagonal expansion and recession covariance blocks stored in `vcov_expansion[h + 1]` and `vcov_recession[h + 1]`,
- ``\hat{V}_h^{ER}`` captures cross-regime covariance induced by overlapping observations and smooth weights, yielding exact difference variance blocks in `vcov_diff[h + 1]`.

Using ``z_{t-1}`` rather than contemporaneous ``z_t`` guarantees that regime weights are predetermined with respect to date-``t`` structural shocks, preventing attenuation or selection bias in ``\hat{\beta}_h^E`` and ``\hat{\beta}_h^R``.

### Error Diagnostics

- `SpecificationError`: thrown when `T_obs <= lags + horizon + 2` leaves insufficient degrees of freedom for the doubled interacted parameter block.
- `DimensionMismatch`: thrown when `length(state_var) != size(Y, 1)`.
- `ArgumentError`: thrown when `gamma <= 0`, `regime` is not one of `:both`, `:expansion`, `:recession`, `:difference`, or `h` in `test_regime_difference` falls outside `0:model.horizon`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Linear Local Projections](@ref lp_standard), [Instrumental Variable Local Projections](@ref lp_iv), [Smooth Local Projections](@ref lp_smooth), [Propensity-Score Local Projections](@ref lp_propensity), [Structural Local Projections](@ref lp_structural), [Multivariate Time Series API](@ref api_multivariate).

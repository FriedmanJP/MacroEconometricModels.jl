# [Conditional VAR Forecasting](@id conditional_forecasting)

Conditional forecasting projects a fitted frequentist or Bayesian VAR forward subject to exact or uncertain future paths for selected endogenous variables [waggoner_zha1999, antolin_diaz_petrella_rubio_ramirez2021](@cite). This entry documents path restriction construction (`forecast_condition`) and Waggoner–Zha conditional simulation (`conditional_forecast`) for both `VARModel` and `BVARPosterior`.

## Syntax

```julia
cond = forecast_condition(variable, horizon, value; sd=0.0)

cfc  = conditional_forecast(model::VARModel, conditions, h; Q=nothing, n_sim=1000,
                            conf_level=0.68, seed=nothing, rng=Random.default_rng())

cfc  = conditional_forecast(post::BVARPosterior, conditions, h; Q=nothing,
                            conf_level=0.68, point_estimate=:mean,
                            seed=nothing, rng=Random.default_rng())
```

## Quick Start

```@setup cfc_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260403)
mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
var_fit = estimate_var(us_mp, 2)
ffr_last = to_matrix(us_mp)[end, 3]
```

Condition the quarterly US monetary VAR from [mckay_wolf2023](@citet) on a 4-quarter monetary tightening path raising the federal funds rate by 50 basis points above its terminal level, and display the conditional projection:

```@example cfc_page
conds_hard = [forecast_condition("ffr", h, ffr_last + 0.50) for h in 1:4]
cfc_hard = conditional_forecast(var_fit, conds_hard, 8; n_sim=400, rng=rng)
report(cfc_hard)
```

## Model Specification

In moving-average form, the ``h``-step-ahead realization of a VAR equals its unconditional forecast plus a linear combination of future orthogonalized structural shocks ``\varepsilon = (\varepsilon_{T+1}', \ldots, \varepsilon_{T+h}')' \sim \mathcal{N}(0, I_{nh})`` [waggoner_zha1999](@cite):

```math
y_{T+s} = \hat{y}_{T+s} + \sum_{j=1}^{s} \Psi_{s-j} \varepsilon_{T+j}, \qquad \Psi_s = \Phi_s P, \qquad P = \operatorname{chol}(\Sigma_u)\, Q
```

where:
- ``\hat{y}_{T+s} \in \mathbb{R}^n`` is the unconditional forecast at horizon ``s \in \{1, \ldots, h\}``,
- ``\Phi_s`` are reduced-form Wold moving-average matrices (``\Phi_0 = I_n``) and ``P`` is the structural impact matrix for an orthogonal rotation ``Q \in O(n)`` (defaulting to Cholesky ``Q = I_n``),
- ``\varepsilon_{T+j} \in \mathbb{R}^n`` is the vector of unit-variance future innovations at horizon ``j``.

Collecting ``m`` conditioning restrictions on variables ``i_r`` at horizons ``k_r \le h`` with target values ``\bar{y}_r`` and optional conditioning standard deviations ``\mathrm{sd}_r \ge 0`` yields the linear Gaussian system ``R \varepsilon = r + \eta`` with ``\eta \sim \mathcal{N}(0, \Omega)`` [antolin_diaz_petrella_rubio_ramirez2021](@cite):

```math
\varepsilon \mid (R \varepsilon = r + \eta) \sim \mathcal{N}\!\left(\mu_\varepsilon,\; \Sigma_\varepsilon\right), \qquad \mu_\varepsilon = R'(R R' + \Omega)^{-1} r, \qquad \Sigma_\varepsilon = I_{nh} - R'(R R' + \Omega)^{-1} R
```

where:
- ``R \in \mathbb{R}^{m \times nh}`` places row ``i_r`` of ``\Psi_{k_r - j}`` in block ``j \le k_r`` and zeros for ``j > k_r``,
- ``r \in \mathbb{R}^m`` stores target-minus-unconditional discrepancies ``r_r = \bar{y}_r - \hat{y}_{i_r, T + k_r}``,
- ``\Omega = \operatorname{diag}(\mathrm{sd}_1^2, \ldots, \mathrm{sd}_m^2)`` encodes hard conditions (``\mathrm{sd}_r = 0``) and soft target corridors (``\mathrm{sd}_r > 0``).

## Empirical Usage

### Hard Path Conditioning

Hard conditions (`sd = 0.0`) force every simulated path to match the target observable exactly at the constrained horizons while sampling the remaining unconstrained shock subspace from ``\mathcal{N}(\mu_\varepsilon, \Sigma_\varepsilon)``. Under the default all-shocks Waggoner–Zha construction, the conditional distribution of observables is invariant to the orthogonal rotation `Q`, because ``R'(R R' + \Omega)^{-1} r`` depends only on reduced-form forecast covariances.

### Soft Path Conditioning

Policy scenarios frequently specify an uncertain interest-rate corridor rather than an exact deterministic peg. Supplying a positive `sd` on `forecast_condition` implements soft conditioning via ``\Omega = \operatorname{diag}(\mathrm{sd}_r^2)``, trading off adherence to the target path against shock likelihood under the estimated VAR dynamics:

```@example cfc_page
conds_soft = [
    forecast_condition("ffr", 1, ffr_last + 0.50; sd=0.15),
    forecast_condition("ffr", 2, ffr_last + 0.75; sd=0.20),
    forecast_condition("ffr", 3, ffr_last + 0.75; sd=0.25),
    forecast_condition("ffr", 4, ffr_last + 0.50; sd=0.25),
]
cfc_soft = conditional_forecast(var_fit, conds_soft, 8; n_sim=400, rng=rng)
report(cfc_soft)
```

Compared with `cfc_hard`, the soft corridor keeps the conditional federal funds rate near the scenario path while preserving non-zero forecast uncertainty bands on `ffr` itself during quarters 1–4.

### Bayesian Posterior Conditional Forecasting

Calling `conditional_forecast` on a `BVARPosterior` rebuilds the unconditional path ``\hat{y}^{(s)}`` and impulse system ``R^{(s)}`` for each posterior draw ``(B^{(s)}, \Sigma^{(s)})`` and samples one conditional shock vector ``\varepsilon^{(s)}`` per draw. Predictive credible bands therefore reflect both reduced-form parameter uncertainty and conditional shock uncertainty:

```@example cfc_page
bvar_post = estimate_bvar(us_mp, 2; prior=:minnesota, hyperopt=:glp,
                          n_draws=200, rng=rng)
cfc_bvar = conditional_forecast(bvar_post, conds_soft, 8;
                                conf_level=0.68, point_estimate=:mean, rng=rng)
report(cfc_bvar)
```

Comparing `cfc_bvar.forecast` against `cfc_bvar.unconditional` measures the scenario shift induced by the monetary-policy path on output gap and inflation once parameter shrinkage and posterior uncertainty are taken into account.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `sd` | `Real` | `0.0` | Conditioning standard deviation in `forecast_condition` (`0.0` enforces a hard constraint; `> 0` enforces a soft Gaussian corridor). |
| `Q` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` orthogonal structural rotation matrix (`nothing` uses Cholesky ``Q = I_n``). |
| `n_sim` | `Int` | `1000` | Number of conditional shock draws on `VARModel` (`BVARPosterior` draws one conditional trajectory per posterior draw). |
| `conf_level` | `Real` | `0.68` | Nominal forecast interval coverage probability (`DEFAULT_CI_MACRO`). |
| `point_estimate` | `Symbol` | `:mean` | Posterior conditional forecast summary on `BVARPosterior` (`:mean` or `:median`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for conditional shock sampling. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed stored in `manifest` for reproducible draws. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `ForecastCondition{T}` | `variable`, `horizon`, `value`, `sd` | Passed in a vector to `conditional_forecast` |
| `ConditionalForecast{T}` | `forecast`, `ci_lower`, `ci_upper`, `horizon`, `conf_level`, `varnames`, `conditions`, `unconditional`, `shocks`, `identification`, `n_draws`, `manifest` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `point_estimate`, `has_uncertainty`, `uncertainty_bounds`, `report`, `plot_result` |

## Methodology

### SVD Minimum-Norm Conditional Sampler

To prevent numerical ill-conditioning when hard restrictions span multiple consecutive horizons or nearly collinear variables, `conditional_forecast` forms the conditional mean ``\mu_\varepsilon`` and conditional covariance factor ``\Sigma_\varepsilon^{1/2}`` via singular value decomposition of ``R`` (for hard conditions) or regularized symmetric eigendecomposition of ``R R' + \Omega`` (for soft conditions). Every simulated vector ``\varepsilon^{(s)} = \mu_\varepsilon + \Sigma_\varepsilon^{1/2} z^{(s)}`` satisfies hard restrictions up to machine precision while keeping the conditional covariance strictly positive semidefinite [waggoner_zha1999, antolin_diaz_petrella_rubio_ramirez2021](@cite).

### Error Diagnostics

- Non-positive forecast horizon `h < 1`, non-positive `n_sim < 1`, `sd < 0`, condition horizons outside `1:h`, unknown variable names or indices, or `conf_level` outside ``(0, 1)`` throw `ArgumentError`.
- Supplying a non-square or non-orthogonal matrix `Q` throws `ArgumentError` or `DimensionMismatch`.
- Passing an empty condition vector or conflicting hard constraints on the same `(variable, horizon)` pair throws `ArgumentError`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Reduced-Form Vector Autoregression](@ref var), [Bayesian Vector Autoregression](@ref bvar), [Impulse Response Analysis](@ref impulse_responses), [Sequence-Space Policy Counterfactuals](@ref sequence_space_counterfactuals), [Multivariate Time Series API](@ref api_multivariate).

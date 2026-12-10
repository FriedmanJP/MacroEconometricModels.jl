# [Zero-Restriction SVAR](@id svar_zero_restrictions)

Zero-restriction structural vector autoregressions point-identify orthogonal structural shocks ``\varepsilon_t`` from reduced-form residuals ``u_t`` by imposing exclusion restrictions on contemporaneous impact responses, structural equation matrices ``(A, B)``, or cumulative long-run multipliers [sims1980, sims1986, blanchard_quah1989, amisano_giannini1997](@cite). This entry documents Cholesky recursive identification (`identify_cholesky`, `cholesky_factor`), Blanchard–Quah long-run identification (`identify_long_run`), pattern specification (`recursive_pattern`, `blanchard_quah_pattern`, `a_model_pattern`, `b_model_pattern`, `ab_model_pattern`), rank-and-order verification (`check_identification`), and Amisano–Giannini concentrated maximum-likelihood estimation (`estimate_svar`).

## Syntax

```julia
Q_chol = identify_cholesky(model)
L_chol = cholesky_factor(model)
Q_lr   = identify_long_run(model)

pat    = recursive_pattern(n)
pat    = blanchard_quah_pattern(n)
pat    = a_model_pattern(A_pat)
pat    = b_model_pattern(B_pat)
pat    = ab_model_pattern(A_pat, B_pat; long_run=nothing)

id_st  = check_identification(model, pat; n_points=10, rng=Random.default_rng(),
                              seed=nothing, long_run_matrix=nothing)
svar   = estimate_svar(model, pat; n_starts=5, max_iter=400,
                       rng=Random.default_rng(), seed=nothing,
                       long_run_matrix=nothing, shock_names=nothing)
```

## Quick Start

```@setup svar_zero_page
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(20260410)
mp = load_example(:mp_shocks)
us_mp = dropna(mp[:, ["ygap", "infl", "ffr"]])
var_fit = estimate_var(us_mp, 2)
```

Estimate an overidentified Amisano–Giannini AB-model structural VAR on the quarterly US monetary block (`ygap`, `infl`, `ffr`) from [mckay_wolf2023](@citet) where the federal funds rate reacts contemporaneously to inflation while output gap responds with a one-quarter lag, and inspect the structural estimates and likelihood-ratio overidentification test:

```@example svar_zero_page
A_pat = [1.0 0.0 0.0;
         NaN 1.0 0.0;
         0.0 NaN 1.0]
B_pat = [NaN 0.0 0.0;
         0.0 NaN 0.0;
         0.0 0.0 NaN]
pat_ab = ab_model_pattern(A_pat, B_pat)
svar_ab = estimate_svar(var_fit, pat_ab;
                        shock_names=["Demand", "Inflation", "Monetary"],
                        n_starts=4, max_iter=200, rng=rng)
report(svar_ab)
```

## Model Specification

A structural VAR maps reduced-form innovations ``u_t \sim (0, \Sigma_u)`` to unit-variance, mutually uncorrelated structural shocks ``\varepsilon_t \sim (0, I_n)`` through the general AB-model of [amisano_giannini1997](@citet):

```math
A u_t = B \varepsilon_t, \qquad B_0 = A^{-1} B, \qquad \Sigma_r = B_0 B_0' = A^{-1} B B' A^{-T}
```

where:
- ``A \in \mathbb{R}^{n \times n}`` captures contemporaneous structural feedback among endogenous variables (`NaN` entries denote free parameters, finite entries denote fixed restrictions such as `0.0` or `1.0`),
- ``B \in \mathbb{R}^{n \times n}`` governs structural shock scaling and contemporaneous shock linkages,
- ``B_0 = A^{-1} B`` is the structural impact matrix, nesting the recursive Cholesky model (`A` unit lower-triangular, `B` diagonal) and the A-model (`B = I_n`) or B-model (`A = I_n`) as special cases [sims1986, kilian_lutkepohl2017](@cite).

Concentrated Gaussian maximum likelihood maximizes the log-likelihood over the free entries of ``(A, B)`` and yields an exact likelihood-ratio test whenever the pattern imposes more than ``n(n - 1)/2`` independent restrictions:

```math
\ell(A, B) = -\frac{T_{\mathrm{eff}}}{2}\!\left[\log |B|^2 - \log |A|^2 + \operatorname{tr}\!\left(B^{-1} A \hat{\Sigma}_u A' B^{-T}\right)\right], \qquad \mathrm{LR} = T_{\mathrm{eff}}\!\left(\log |\hat{\Sigma}_r| - \log |\hat{\Sigma}_u|\right)
```

where:
- ``\hat{\Sigma}_u`` is the unrestricted ML residual covariance of the reduced-form VAR over ``T_{\mathrm{eff}} = T - p`` observations,
- ``\hat{\Sigma}_r = (\hat{A}^{-1} \hat{B})(\hat{A}^{-1} \hat{B})'`` is the model-implied covariance at the constrained MLE,
- ``\mathrm{LR}`` follows an asymptotic ``\chi^2(\mathrm{lr\_df})`` distribution with ``\mathrm{lr\_df} = n(n + 1)/2 - n_{\mathrm{free}}`` overidentifying degrees of freedom.

Under [blanchard_quah1989](@citet) long-run identification (`identify_long_run`, `blanchard_quah_pattern`), restrictions instead constrain the cumulative long-run multiplier matrix ``C(1) B_0 = \left(I_n - \sum_{\ell=1}^p A_\ell\right)^{-1} B_0`` to be lower-triangular so shocks ordered later exert zero permanent effect on earlier variables.

## Empirical Usage

### Identification Status Verification

Before running numerical maximum likelihood, `check_identification` evaluates both the order condition ``n_{\mathrm{free}} \le n(n + 1)/2 + n_{\mathrm{LR}}`` and the generic local Jacobian rank condition at randomized parameter draws, classifying any `SVARPattern` into `:exact`, `:over`, or `:under`:

```@example svar_zero_page
id_status = check_identification(var_fit, pat_ab; rng=rng)
report(id_status)
```

Because `pat_ab` fixes the contemporaneous response of `ffr` to `ygap` to zero (`A[3, 1] = 0.0`), it leaves ``5`` free parameters against ``n(n + 1)/2 = 6`` unique moments in ``\hat{\Sigma}_u``, giving `status = :over` with one overidentifying restriction tested automatically by `svar_ab.lr_stat`.

### Recursive Cholesky Identification

When variables follow a recursive timing hierarchy (`ygap` slowest, `infl` intermediate, `ffr` reacting contemporaneously to both), `recursive_pattern` solves the exact closed-form Cholesky MLE and reproduces `identify_cholesky(var_fit)` with zero overidentifying degrees of freedom:

```@example svar_zero_page
svar_rec = estimate_svar(var_fit, recursive_pattern(3);
                         shock_names=["Demand", "Inflation", "Monetary"])
ir_rec = irf(svar_rec, 12)
report(ir_rec)
```

### Blanchard–Quah Long-Run Identification

To separate permanent supply shocks from transitory demand disturbances on stationary quarterly US real GDP growth and unemployment changes from FRED-QD [blanchard_quah1989](@cite), pass `blanchard_quah_pattern` to `estimate_svar` (or `method=:long_run` directly to `irf`):

```@example svar_zero_page
qd = load_example(:fred_qd)
bq_data = dropna(apply_tcode(qd[:, ["GDPC1", "UNRATE"]]))
var_bq = estimate_var(bq_data, 4)
svar_bq = estimate_svar(var_bq, blanchard_quah_pattern(2);
                        shock_names=["Supply", "Demand"])
ir_bq = irf(svar_bq, 16)
report(ir_bq)
```

![Long-run Blanchard-Quah structural impulse responses](../assets/plots/irf_longrun.svg)
![Long-run Blanchard-Quah structural impulse responses (dark)](../assets/plots/irf_longrun_dark.svg)

Under `blanchard_quah_pattern(2)`, the cumulative long-run response of real GDP growth (`GDPC1`) to the demand shock vanishes identically, pinning down the orthogonal rotation `Q` without imposing contemporaneous exclusion restrictions.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `long_run` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` long-run zero mask on ``C(1) B_0`` in `ab_model_pattern`. |
| `n_points` | `Int` | `10` | Random generic parameter points evaluated for the Jacobian rank test in `check_identification`. |
| `long_run_matrix` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional override for the cumulative reduced-form multiplier ``C(1)`` in `check_identification` and `estimate_svar`. |
| `n_starts` | `Int` | `5` | Multi-start LBFGS initializations in `estimate_svar` for general AB patterns. |
| `max_iter` | `Int` | `400` | Maximum LBFGS iterations per start in `estimate_svar`. |
| `shock_names` | `Union{Nothing,Vector{String}}` | `nothing` | Optional length-`n` structural shock names (`nothing` defaults to `["Shock 1", ..., "Shock n"]`). |
| `rng` | `AbstractRNG` | `Random.default_rng()` | Random number generator for multi-start perturbations and rank probes. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed for reproducible multi-start optimization. |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `SVARPattern{T}` | `A`, `B`, `long_run` | `check_identification`, `estimate_svar` |
| `IdentificationStatus` | `status`, `orders`, `ranks`, `n_overidentifying` | `report` |
| `SVARModel{T}` | `A`, `B`, `Q`, `vcov`, `se`, `loglik`, `lr_stat`, `lr_df`, `lr_pvalue`, `pattern`, `identification`, `varnames`, `shock_names`, `model` | `point_estimate`, `irf`, `fevd`, `historical_decomposition`, `test_overidentification`, `report` |

## Methodology

### Multi-Start Concentrated Maximum Likelihood

`estimate_svar` dispatches `recursive_pattern` directly to the closed-form Cholesky factor ``L = \operatorname{chol}(\hat{\Sigma}_u)`` and `blanchard_quah_pattern` directly to the lower-triangular Cholesky factor of ``C(1) \hat{\Sigma}_u C(1)'`` with positive diagonal sign normalization. For general just-identified or overidentified AB patterns, it launches `n_starts` parallel LBFGS optimizations initialized from a Cholesky-consistent point plus randomized perturbations, computes asymptotic standard errors from the inverse observed information matrix, and reports the overidentifying LR test when `lr_df > 0`.

### Error Diagnostics

- Underidentified patterns failing the order or local Jacobian rank condition throw `IdentificationError` inside `estimate_svar`.
- Non-stationary reduced-form VARs where ``I_n - \sum_{\ell=1}^p A_\ell`` is singular throw `SingularSystemError` or `ArgumentError` in `identify_long_run` and `blanchard_quah_pattern`.
- Supplying mixed non-Blanchard–Quah long-run zero masks on stationary VARs throws `ArgumentError` (use [Structural VECM](@ref svec) for cointegrated systems or [Sign-Restricted SVAR](@ref svar_sign_restrictions) for zero-and-sign restrictions).
- Dimension mismatches between `SVARPattern`, `model`, or `shock_names` throw `ArgumentError` or `DimensionMismatch`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sign-Restricted SVAR](@ref svar_sign_restrictions), [Proxy SVAR](@ref svar_proxy), [Structural VECM](@ref svec), [Reduced-Form Vector Autoregression](@ref var), [Impulse Response Analysis](@ref impulse_responses), [Multivariate Time Series API](@ref api_multivariate).

# [Variance Ratio Tests](@id variance_ratio)

Variance ratio tests evaluate whether the increments of a financial or macroeconomic series follow a martingale difference sequence—implying that the variance of ``q``-period differences grows linearly with the holding horizon ``q``. This page documents `test_variance_ratio`, which implements overlapping Lo–MacKinlay variance ratios, Chow–Denning joint multi-horizon testing, Wright nonparametric rank and sign tests, and Kim wild-bootstrap inference.

```@setup variance_ratio
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202613)

qd = load_example(:fred_qd)
lpce = log.(filter(!isnan, to_vector(qd, "PCECC96")))
lgdp = log.(filter(!isnan, to_vector(qd, "GDPC1")))

nile = load_example(:nile)
y_nile = to_vector(nile)
```

## Syntax

```julia
r_vr = test_variance_ratio(y;
    q=[2, 4, 8, 16],
    method=:lomackinlay,
    n_boot=0,
    robust=true,
    boot_weights=:rademacher,
    seed=nothing,
    rng=Random.default_rng())
```

## Quick Start

Test whether U.S. quarterly log real personal consumption expenditures (`PCECC96` from FRED-QD) obey the random-walk hypothesis across horizons ``q \in \{2, 4, 8, 16\}`` using heteroskedasticity-robust Lo–MacKinlay and Chow–Denning statistics:

```@example variance_ratio
r_pce = test_variance_ratio(lpce; q=[2, 4, 8, 16], method=:lomackinlay, robust=true)
report(r_pce)
```

Add nonparametric Wright rank and sign statistics (`method=:wright`) alongside Kim wild-bootstrap p-values (`n_boot=99`):

```@example variance_ratio
r_pce_wr = test_variance_ratio(lpce; q=[2, 4, 8], method=:wright, n_boot=99, rng=rng)
report(r_pce_wr)
```

## Model Specification

For a level series ``y_0, y_1, \dots, y_T`` with first differences ``r_t = y_t - y_{t-1}`` and sample mean ``\hat{\mu} = T^{-1}(y_T - y_0)``, the bias-adjusted overlapping variance ratio at holding period ``q \ge 2`` [lo_mackinlay1988](@cite) compares ``q^{-1}`` times the variance of ``q``-period differences against the 1-period variance:

```math
\text{VR}(q) = \frac{\hat{\sigma}_q^2}{\hat{\sigma}_1^2}, \qquad \hat{\sigma}_1^2 = \frac{1}{T - 1}\sum_{t=1}^{T}(r_t - \hat{\mu})^2, \qquad \hat{\sigma}_q^2 = \frac{1}{m}\sum_{t=q}^{T}(y_t - y_{t-q} - q\hat{\mu})^2
```

where:
- ``m = q(T - q + 1)(1 - q/T)`` is the small-sample degrees-of-freedom divisor ensuring unbiasedness under a random walk with drift
- ``\text{VR}(q) = 1`` under the null hypothesis of uncorrelated increments; ``\text{VR}(q) > 1`` indicates positive serial correlation (momentum), whereas ``\text{VR}(q) < 1`` indicates mean reversion
- ``\hat{\sigma}_1^2`` and ``\hat{\sigma}_q^2`` are the one-period and overlapping ``q``-period return variance estimators

To control family-wise size when testing multiple horizons ``q_1, \dots, q_K`` simultaneously, [chow_denning1993](@cite) form the maximum absolute statistic over all horizons, while [wright2000](@cite) replaces ``r_t`` with exact finite-sample rank scores ``r_{1t}, r_{2t}`` and sign scores ``s_t``:

```math
Z^*(q) = \frac{\text{VR}(q) - 1}{\sqrt{\hat{\theta}(q)}}, \qquad \text{CD}^* = \max_{1 \le i \le K} \big|Z^*(q_i)\big|, \qquad \hat{\theta}(q) = \sum_{j=1}^{q-1}\left(\frac{2(q - j)}{q}\right)^2 \hat{\delta}(j)
```

where:
- ``\hat{\delta}(j)`` is the heteroskedasticity-consistent asymptotic variance weight for lag-``j`` squared demeaned increment products
- ``Z^*(q) \xrightarrow{d} \mathcal{N}(0, 1)`` under conditional heteroskedasticity and uncorrelated increments
- ``\text{CD}^*`` is evaluated against the Studentized Maximum Modulus (SMM) distribution with ``K`` horizons (or wild-bootstrap critical values when `n_boot > 0`)

## Empirical Usage

### Macroeconomic Random-Walk Testing

Under the permanent-income hypothesis, quarterly log real consumption (`PCECC96` in FRED-QD [mccracken_ng2020](@cite)) should closely approximate a random walk with drift, whereas persistent aggregate output (`GDPC1`) often exhibits short-horizon positive autocorrelation (`VR(q) > 1`) driven by business-cycle dynamics. Testing `lgdp` with `method=:lomackinlay` and Kim's wild bootstrap [kim2006](@cite) quantifies short-horizon predictability while remaining valid under volatility clustering:

```@example variance_ratio
r_gdp = test_variance_ratio(lgdp; q=[2, 4, 8, 16], method=:lomackinlay,
                            robust=true, n_boot=99, boot_weights=:rademacher, rng=rng)
report(r_gdp)
```

The heteroskedasticity-robust ``Z^*(q)`` statistics and joint Chow–Denning test detect positive short-horizon momentum in real GDP growth (``\text{VR}(q) > 1``), confirmed by the wild-bootstrap p-value.

### Mean-Reverting Series Contrast

By contrast, when a series reverts around a level or regime rather than accumulating permanent innovations, multi-period differences grow more slowly than ``q``, driving ``\text{VR}(q)`` sharply below one. Applying `test_variance_ratio` with Wright's rank and sign statistics [wright2000](@cite) to annual Nile River flows (`:nile`) highlights strong mean reversion (``\text{VR}(q) < 1``) that rejects the random-walk null across both parametric and nonparametric statistics:

```@example variance_ratio
r_nile = test_variance_ratio(y_nile; q=[2, 4, 8], method=:wright, robust=true)
report(r_nile)
```

### Wild-Bootstrap Multiplier Comparison

Finite-sample asymptotic approximations for overlapping variance ratios can exhibit right-skewed size distortions when ``q/T`` is non-negligible. Setting `n_boot > 0` activates the wild bootstrap of [kim2006](@cite), multiplying demeaned increments by independent zero-mean, unit-variance weights (`:rademacher` taking ``\pm 1`` or `:normal` standard Gaussian draws) to preserve any conditional heteroskedasticity pattern:

```@example variance_ratio
r_boot_norm = test_variance_ratio(lpce; q=[2, 4, 8], method=:lomackinlay,
                                  n_boot=99, boot_weights=:normal, rng=rng)
report(r_boot_norm)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `q` | `AbstractVector{Int}` | `[2, 4, 8, 16]` | Holding horizons ``q \ge 2`` at which overlapping variance ratios are evaluated. |
| `method` | `Symbol` | `:lomackinlay` | Test suite: `:lomackinlay` (parametric ``Z`` / ``Z^*`` and Chow–Denning) or `:wright` (adds nonparametric rank `R1`, `R2` and sign `S1` statistics). |
| `n_boot` | `Int` | `0` | Number of Kim wild-bootstrap replications (`0` skips bootstrap and uses asymptotic SMM/normal p-values). |
| `robust` | `Bool` | `true` | Report heteroskedasticity-robust ``Z^*(q)`` and ``\text{CD}^*`` as the primary `StatsAPI.pvalue` (`false` selects homoskedastic ``Z`` / ``\text{CD}``). |
| `boot_weights` | `Symbol` | `:rademacher` | Wild-bootstrap multiplier distribution: `:rademacher` or `:normal`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding `rng` for reproducible wild-bootstrap draws. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit random number generator used when `n_boot > 0`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `VarianceRatioResult{T}` | `q::Vector{Int}`, `vr::Vector{T}`, `z::Vector{T}`, `z_star::Vector{T}`, `z_pvalue::Vector{T}`, `z_star_pvalue::Vector{T}`, `cd_stat::T`, `cd_pvalue::T`, `cd_star_stat::T`, `cd_star_pvalue::T`, `method::Symbol`, `robust::Bool`, `wright::Bool`, `R1::Vector{T}`, `R2::Vector{T}`, `S1::Vector{T}`, `R1_pvalue::Vector{T}`, `R2_pvalue::Vector{T}`, `S1_pvalue::Vector{T}`, `bootstrap::Int`, `boot_weights::Symbol`, `seed::Int`, `z_star_boot_pvalue::Vector{T}`, `cd_boot_pvalue::T`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Overlapping Multi-Horizon Variance

Variance ratios exploit the identity ``\operatorname{Var}(y_t - y_{t-q}) = q \operatorname{Var}(r_t)\big(1 + 2\sum_{k=1}^{q-1}(1 - k/q)\rho_k\big)``, so ``\text{VR}(q) - 1`` equals a Bartlett-weighted linear combination of the first ``q - 1`` increment autocorrelations [hamilton1994](@cite). Individual ``Z(q)`` and ``Z^*(q)`` tests suffer from multiple-testing size inflation when evaluated across a grid of horizons; `cd_stat` and `cd_star_stat` control overall size via the Šidák/SMM upper bound ``p_{\text{CD}} = 1 - (1 - 2\Phi(-\text{CD}))^K`` [chow_denning1993](@cite).

### Nonparametric Rank Inference

Under heavy tails or non-Gaussian return distributions, Wright's rank statistics (`R1` using standardized linear ranks, `R2` using inverse-normal van der Waerden scores) and sign statistic (`S1`) achieve exact finite-sample null distributions free of nuisance volatility parameters [wright2000](@cite).

### Wild-Bootstrap Resampling

When `n_boot > 0`, `test_variance_ratio` generates thread-invariant per-replication seeds from the resolved RNG and computes empirical two-sided p-values for both each individual horizon (`z_star_boot_pvalue`) and the joint Chow–Denning maximum (`cd_boot_pvalue`) [kim2006](@cite).

### Error Diagnostics

- `ArgumentError`: raised when `q` is empty, contains values ``q < 2`` or ``q \ge T - 1``, `method` is not `:lomackinlay` or `:wright`, `boot_weights` is not `:rademacher` or `:normal`, `n_boot < 0`, the input contains non-finite values, or the increment series has zero variance.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Classical Unit Root Tests](@ref classical_unit_root), [Break-Robust Unit Root Tests](@ref break_unit_root), [Serial Correlation Diagnostics](@ref serial_correlation_tests), [Autocorrelation Analysis](@ref autocorrelation), [Hypothesis Testing API](@ref api_teststat).

# [Explosive Bubble Detection](@id explosive_bubbles)

Right-tailed recursive unit-root tests detect episodes of mildly explosive asset-price exuberance and date-stamp their origination and collapse in real time. This page documents the Sup-ADF test (`test_sadf`) and the Generalized Sup-ADF test (`test_gsadf`) with backward sup-ADF monitoring sequences and wild-bootstrap heteroskedasticity-robust critical values.

```@setup explosive_bubbles
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202614)

# Calibrated quarterly asset price-to-rent index (T = 80) with a mildly explosive
# rational-bubble episode in quarters 45..60 followed by collapse
T_bub = 80
y_bub = zeros(T_bub)
y_bub[1] = 10.0
for t in 2:T_bub
    if 45 <= t <= 60
        y_bub[t] = 1.06 * y_bub[t - 1] + 0.20 * randn(rng)
    elseif t == 61
        y_bub[t] = y_bub[44] + 0.25 * randn(rng)
    else
        y_bub[t] = y_bub[t - 1] + 0.20 * randn(rng)
    end
end
bub_dates = ["$(2000 + (t - 1) ÷ 4)Q$(mod1(t, 4))" for t in 1:T_bub]

# Non-explosive macroeconomic benchmark: U.S. log real GDP (last 80 quarters of FRED-QD)
qd = load_example(:fred_qd)
lgdp_all = log.(filter(!isnan, to_vector(qd, "GDPC1")))
lgdp_80 = lgdp_all[end - 79:end]
```

## Syntax

```julia
# Fixed-start right-tailed Sup-ADF test (Phillips, Wu, and Yu 2011)
r_sadf = test_sadf(y;
    r0=:auto, lags=0, n_sim=999, cv=:asymptotic,
    seed=nothing, rng=Random.default_rng(), dates=nothing)

# Rolling-window double-sup Generalized SADF test (Phillips, Shi, and Yu 2015)
r_gsadf = test_gsadf(y;
    r0=:auto, lags=0, n_sim=999, cv=:asymptotic,
    seed=nothing, rng=Random.default_rng(), dates=nothing)
```

## Quick Start

Detect and date-stamp the explosive bubble episode in `y_bub` with `test_gsadf` and print the full test summary and stamped intervals:

```@example explosive_bubbles
r_gsadf = test_gsadf(y_bub; lags=0, n_sim=99, rng=rng, dates=bub_dates)
report(r_gsadf)
```

Compare with the fixed-start `test_sadf` test on the same series:

```@example explosive_bubbles
r_sadf = test_sadf(y_bub; lags=0, n_sim=99, rng=rng, dates=bub_dates)
report(r_sadf)
```

## Model Specification

Standard unit-root tests are left-tailed (testing ``\rho = 1`` against ``\rho < 1``). Bubble detection flips the alternative to the **right tail**, testing the random-walk null ``H_0\colon \delta = 0`` against a mildly explosive root ``H_1\colon \delta > 0`` in the intercept-only ADF regression [dickey_fuller1979](@cite) estimated over rolling subsamples ``[\lfloor r_1 T\rfloor, \lfloor r_2 T\rfloor]``:

```math
\Delta y_t = \mu + \delta y_{t-1} + \sum_{j=1}^{p} \psi_j \Delta y_{t-j} + \varepsilon_t, \qquad t \in \big\{\lfloor r_1 T\rfloor, \dots, \lfloor r_2 T\rfloor\big\}
```

where:
- ``r_1 \in [0, r_2 - r_0]`` and ``r_2 \in [r_0, 1]`` are the normalized start and end fractions of the rolling window
- ``r_0`` is the minimum window fraction (`:auto` applies the rule ``r_0 = 0.01 + 1.8/\sqrt{T}`` of [psy2015](@cite))
- ``\text{ADF}_{r_1}^{r_2} = \hat{\delta}/\operatorname{se}(\hat{\delta})`` is the right-tailed ``t``-statistic on ``y_{t-1}``

The fixed-start Sup-ADF statistic [psy2011](@cite) holds ``r_1 = 0`` fixed and maximizes over expanding end points ``r_2``, whereas the Generalized Sup-ADF statistic [psy2015](@cite) takes a double supremum over both ``r_1`` and ``r_2`` to preserve consistency when multiple bubbles form and collapse within one sample:

```math
\text{SADF}(r_0) = \sup_{r_2 \in [r_0, 1]} \text{ADF}_{0}^{r_2}, \qquad \text{BSADF}_{r_2}(r_0) = \sup_{r_1 \in [0, r_2 - r_0]} \text{ADF}_{r_1}^{r_2}, \qquad \text{GSADF}(r_0) = \sup_{r_2 \in [r_0, 1]} \text{BSADF}_{r_2}(r_0)
```

where:
- ``\text{BSADF}_{r_2}(r_0)`` is the backward sup-ADF monitoring sequence evaluated at each date ``r_2``
- ``\text{cv}_{r_2}^{0.95}`` (`cv_seq`) is the corresponding 95% right-tailed null critical-value path
- An explosive episode begins when ``\text{BSADF}_{r_2}`` crosses above ``\text{cv}_{r_2}^{0.95}`` and terminates when it falls back below the threshold

## Empirical Usage

### Real-Time Bubble Date-Stamping

On `y_bub`, both `test_sadf` and `test_gsadf` reject the unit-root null at the 1% level, and `test_gsadf` stamps the explosive run accurately inside quarters 45–60. Visualizing the BSADF sequence alongside its 95% critical-value envelope highlights the origination and collapse dates:

```julia
plot_result(r_gsadf)
```

![BSADF bubble monitoring sequence](../assets/plots/bubble_monitor.svg)
![BSADF bubble monitoring sequence (dark)](../assets/plots/bubble_monitor_dark.svg)

### Wild-Bootstrap Heteroskedasticity-Robust Inference

Asset returns frequently display unconditional volatility shifts and conditional heteroskedasticity, which can inflate right-tailed rejections under homoskedastic random-walk simulations. Setting `cv=:wildboot` implements the recursive wild-bootstrap critical values of [phillips_shi2020](@cite), preserving time-varying innovation variance and addressing multiplicity in recursive date-stamping:

```@example explosive_bubbles
r_wb = test_gsadf(y_bub; lags=0, n_sim=99, cv=:wildboot, rng=rng, dates=bub_dates)
report(r_wb)
```

### Non-Explosive Macroeconomic Benchmark

Evaluating `test_gsadf` on U.S. quarterly log real GDP (`GDPC1` from FRED-QD) illustrates null behavior on a standard ``I(1)`` trending macroeconomic series without explosive bubble dynamics:

```@example explosive_bubbles
r_gdp_bub = test_gsadf(lgdp_80; lags=1, n_sim=99, cv=:asymptotic, rng=rng)
report(r_gdp_bub)
```

The GSADF test cleanly fails to reject the unit-root null on U.S. real GDP, confirming that steady exponential output growth (linear drift in log levels) is not conflated with a mildly explosive autoregressive root.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `r0` | `Union{Symbol,Real}` | `:auto` | Minimum window fraction in ``(0, 1)``; `:auto` uses ``0.01 + 1.8/\sqrt{T}``. |
| `lags` | `Int` | `0` | Fixed number of augmenting lagged differences ``p`` in every subsample ADF regression. |
| `n_sim` | `Int` | `999` | Number of null Monte Carlo or wild-bootstrap replications for critical values and p-values. |
| `cv` | `Symbol` | `:asymptotic` | Null simulation scheme: `:asymptotic` (homoskedastic random walk) or `:wildboot` (heteroskedasticity-robust recursive wild bootstrap). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional deterministic integer seed overriding `rng`. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit random number generator for null simulations. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional date labels used when printing stamped bubble episodes. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `BubbleResult{T}` | `kind::Symbol` (`:sadf` or `:gsadf`), `statistic::T`, `pvalue::T`, `critical_values::Dict{Int,T}`, `bsadf::Vector{T}`, `cv_seq::Vector{T}`, `r2_index::Vector{Int}`, `episodes::Vector{Tuple{Int,Int}}`, `r0::T`, `adflag::Int`, `cv_method::Symbol`, `mc_reps::Int`, `nobs::Int`, `dates::Union{Nothing,Vector{String}}` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Recursive Window Calibration

For each end point ``r_2 \in \{\lfloor r_0 T\rfloor, \dots, T\}``, `test_gsadf` evaluates every start index ``r_1 \in \{1, \dots, r_2 - \lfloor r_0 T\rfloor + 1\}`` and takes the supremum to form `bsadf`. Under `cv=:asymptotic`, `n_sim` random-walk paths of exact sample length ``T`` with drift ``T^{-\eta}`` are simulated to construct exact finite-sample upper 90%, 95%, and 99% quantiles for both the global statistic (`critical_values`) and every date-stamping horizon (`cv_seq`) [psy2015](@cite). Under `cv=:wildboot`, residuals from the restricted unit-root regression are multiplied by independent standard normal draws before recursively reconstructing null trajectories [phillips_shi2020](@cite).

### Right-Tailed Decision Rule

Because explosive alternatives correspond to ``\delta > 0``, rejection occurs strictly in the **upper** tail (`statistic > critical_values[5]`). All null replications use pre-drawn per-iteration seeds so results are invariant to thread count [hamilton1994](@cite).

### Error Diagnostics

- `ArgumentError`: raised when `lags < 0`, `n_sim < 1`, `cv` is not `:asymptotic` or `:wildboot`, `r0` is outside ``(0, 1)``, the implied minimum window ``\lfloor r_0 T\rfloor`` leaves too few degrees of freedom for the ADF regression (`lags + 4`), `dates` length mismatches `length(y)`, or the series is constant or contains non-finite entries.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Classical Unit Root Tests](@ref classical_unit_root), [Break-Robust Unit Root Tests](@ref break_unit_root), [Multiple Structural Break Dating](@ref multiple_break_dating), [Hypothesis Testing API](@ref api_teststat).

# [Trend-Cycle Filters & Seasonal Adjustment](@id filters_seasonal)

Univariate trend-cycle decompositions and seasonal adjustment separate observed macroeconomic series into permanent trends, business-cycle fluctuations, recurring within-year seasonality, and irregular shocks. This page covers penalized smoothers ([`filter_hp`](@ref), [`filter_boosted_hp`](@ref)), regression and band-pass filters ([`filter_hamilton`](@ref), [`filter_baxter_king`](@ref), [`filter_bandpass`](@ref)), ARIMA and correlated unobserved-components permanent–transitory decompositions ([`filter_beveridge_nelson`](@ref)), pure-Julia X-13ARIMA-SEATS seasonal adjustment ([`filter_x13`](@ref)), unified component accessors (`trend`, `cycle`, `seasonal`, `adjusted`), and container-level [`apply_filter`](@ref).

```@setup filters_seas
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(2026)

# Quarterly synthetic trend-cycle benchmark and real U.S. industrial production
sim_tc = dgp_trend_cycle(rng; trend=:rw, drift=0.05, period=16.0, rho=0.88,
                         sigma_trend=0.25, sigma_cycle=0.8, sigma_noise=0.1, T=180)
y_sim = sim_tc.y

fred_m = load_example(:fred_md)
y_ip = filter(isfinite, log.(fred_m[:, "INDPRO"]))[end-239:end]

# Box-Jenkins monthly international airline passengers (1949–1960, 144 obs.)
airline = Float64[
    112,118,132,129,121,135,148,148,136,119,104,118,
    115,126,141,135,125,149,170,170,158,133,114,140,
    145,150,178,163,172,178,199,199,184,162,146,166,
    171,180,193,181,183,218,230,242,209,191,172,194,
    196,196,236,235,229,243,264,272,237,211,180,201,
    204,188,235,227,234,264,302,293,259,229,203,229,
    242,233,267,269,270,315,364,347,312,274,237,278,
    284,277,317,313,318,374,413,405,355,306,271,306,
    315,301,356,348,355,422,465,467,404,347,305,336,
    340,318,362,348,363,435,491,505,404,359,310,337,
    360,342,406,396,420,472,548,559,463,407,362,405,
    417,391,419,461,472,535,622,606,508,461,390,432]
```

## Syntax

```julia
# Trend-cycle filters (accept AbstractVector or univariate TimeSeriesData)
r_hp  = filter_hp(y; lambda=1600)
r_bhp = filter_boosted_hp(y; lambda=1600, stopping=:bic, max_iter=100, alpha=0.05)
r_ham = filter_hamilton(y; h=8, p=4)
r_bk  = filter_baxter_king(y; pl=6, pu=32, K=12)
r_bn  = filter_beveridge_nelson(y; method=:arima, p=:auto, q=:auto, max_terms=500, cycle_order=2)
r_bp  = filter_bandpass(y, f_low, f_high)

# Pure-Julia X-13ARIMA-SEATS seasonal adjustment (SEATS and X-11)
r_x13 = filter_x13(y; frequency=12, method=:seats, start=(1, 1), transform=:auto,
                   model=:auto, trading_day=false, easter=false, easter_window=8,
                   outliers=true, critical_value=0.0, dates=nothing)

# Container-level multi-variable and panel filtering
d_filt = apply_filter(d::TimeSeriesData, spec; component=:cycle, vars=nothing, kwargs...)
p_filt = apply_filter(d::PanelData, spec; component=:cycle, vars=nothing, kwargs...)

# Unified component accessors
tau = trend(r)        # trend-cycle component (all AbstractFilterResult)
cyc = cycle(r)        # cyclical component (irregular for X13FilterResult)
s   = seasonal(r_x13) # seasonal factor / additive component
sa  = adjusted(r_x13) # seasonally adjusted series
```

## Quick Start

Decompose monthly log U.S. industrial production (`INDPRO`) with the Hodrick–Prescott and Phillips–Shi boosted HP filters:

```@example filters_seas
hp_ip  = filter_hp(y_ip; lambda=129600.0)
bhp_ip = filter_boosted_hp(y_ip; lambda=129600.0, stopping=:bic)
report(bhp_ip)
```

Compare cycle volatility across the Hamilton regression filter, Baxter–King band-pass filter, and Beveridge–Nelson decomposition using the unified `cycle` accessor:

```@example filters_seas
ham_ip = filter_hamilton(y_ip; h=24, p=12)
bk_ip  = filter_baxter_king(y_ip; pl=18, pu=96, K=36)
bn_ip  = filter_beveridge_nelson(y_ip; p=1, q=0)
(hp = round(std(cycle(hp_ip)); digits=4),
 boosted = round(std(cycle(bhp_ip)); digits=4),
 hamilton = round(std(cycle(ham_ip)); digits=4),
 baxter_king = round(std(cycle(bk_ip)); digits=4),
 beveridge_nelson = round(std(cycle(bn_ip)); digits=4))
```

Seasonally adjust the 144-month Box–Jenkins airline passengers series with pure-Julia X-13ARIMA-SEATS:

```@example filters_seas
r_seats = filter_x13(airline; frequency=12, method=:seats, transform=:log)
report(r_seats)
```

## Specification & Usage

### Penalized Smoothing: Hodrick–Prescott & Boosted HP

The Hodrick–Prescott filter [hodrick_prescott1997](@cite) extracts a smooth trend ``\tau_t`` and cyclical residual ``c_t = y_t - \tau_t`` by minimizing a penalized least-squares criterion combining fidelity and second-difference curvature:

```math
\min_{\{\tau_t\}_{t=1}^T} \sum_{t=1}^T (y_t - \tau_t)^2 + \lambda \sum_{t=2}^{T-1} (\tau_{t+1} - 2\tau_t + \tau_{t-1})^2
```

where:
- ``y_t`` is the observed series of length ``T \ge 3``
- ``\tau_t`` is the trend component satisfying the pentadiagonal normal system ``(I + \lambda D_2' D_2)\tau = y`` with ``D_2`` the ``(T-2)\times T`` second-difference operator
- ``\lambda \ge 0`` controls trend smoothness (`6.25` annual, `1600` quarterly, `129600` monthly via the fourth-power frequency scaling rule; ``\lambda = 0`` yields ``\tau = y``)

Because a single HP pass can leave unit-root persistence in the estimated cycle when the underlying trend contains structural breaks or stochastic drift, [`filter_boosted_hp`](@ref) [phillips_shi2021](@cite), [mei_phillips_shi2024](@cite) iteratively reapplies the HP high-pass operator ``(I - S)`` to the cyclical component:

```math
c^{(m)} = (I - S)^m y, \qquad \tau^{(m)} = y - c^{(m)}, \qquad S = (I + \lambda D_2' D_2)^{-1}
```

where:
- ``S`` is the ``T \times T`` HP smoother matrix factored once across all boosting iterations ``m = 1, 2, \ldots, \text{max\_iter}``
- ``c^{(m)}`` and ``\tau^{(m)}`` are the ``m``-times boosted cycle and trend, stopped automatically by the Phillips–Shi information criterion (`stopping=:bic`), an Augmented Dickey–Fuller cycle stationarity test (`stopping=:adf` at level `alpha`), or a fixed iteration count (`stopping=:fixed`)

```@example filters_seas
hp_q   = filter_hp(y_sim; lambda=1600.0)
bhp_bic = filter_boosted_hp(y_sim; lambda=1600.0, stopping=:bic)
bhp_adf = filter_boosted_hp(y_sim; lambda=1600.0, stopping=:adf, alpha=0.05)
(hp_corr = round(cor(cycle(hp_q), sim_tc.cycle); digits=3),
 bic_iters = bhp_bic.iterations,
 bic_corr = round(cor(cycle(bhp_bic), sim_tc.cycle); digits=3),
 adf_iters = bhp_adf.iterations,
 adf_last_p = round(bhp_adf.adf_pvalues[end]; digits=4))
```

On the simulated random-walk-plus-cycle series, `stopping=:adf` terminates in two iterations once unit-root persistence is removed from the cycle (`adf_last_p < 0.001`), whereas `:bic` continues for 36 iterations and extracts a noticeably smoother trend—illustrating the sensitivity of boosted HP stopping criteria documented in [phillips_shi2021](@cite), [mei_phillips_shi2024](@cite).

![Hodrick-Prescott filter trend and cycle decomposition](assets/plots/filter_hp.svg)
![Hodrick-Prescott filter trend and cycle decomposition (dark)](assets/plots/filter_hp_dark.svg)

![Boosted Hodrick-Prescott filter decomposition](assets/plots/filter_boosted_hp.svg)
![Boosted Hodrick-Prescott filter decomposition (dark)](assets/plots/filter_boosted_hp_dark.svg)

### Regression & Band-Pass Filters: Hamilton, Baxter–King & Ideal Band-Pass

To avoid the two-sided endpoint distortion and spurious dynamics of HP smoothing, the Hamilton regression filter [hamilton2018filter](@cite) defines the cyclical component directly as the ``h``-step-ahead forecast error from an OLS projection on ``p`` recent values:

```math
y_{t+h} = \beta_0 + \beta_1 y_t + \beta_2 y_{t-1} + \cdots + \beta_p y_{t-p+1} + v_{t+h}
```

where:
- ``h \ge 1`` is the forecast horizon (`8` quarters or `24` months for a two-year cyclical benchmark)
- ``p \ge 1`` is the lag count (`4` quarterly, `12` monthly), removing any ``I(d)`` trend up to order ``p``
- ``\hat{y}_{t+h}`` is stored as `trend` and the OLS residual ``\hat{v}_{t+h}`` as `cycle` on `valid_range = (h+p):T_obs`

By contrast, [`filter_baxter_king`](@ref) [baxter_king1999](@cite) isolates fluctuations within a target period band ``[p_l, p_u]`` (cutoffs ``\omega_L = 2\pi/p_u``, ``\omega_H = 2\pi/p_l``) using a symmetric truncated moving average whose weights are shifted to sum to zero so that ``I(1)`` and ``I(2)`` trends are annihilated:

```math
c_t = a_0 y_t + \sum_{j=1}^K a_j (y_{t-j} + y_{t+j}), \qquad a_j = B_j - \frac{B_0 + 2\sum_{k=1}^K B_k}{2K + 1}
```

where:
- ``B_0 = (\omega_H - \omega_L)/\pi`` and ``B_j = (\sin(\omega_H j) - \sin(\omega_L j))/(\pi j)`` are the ideal band-pass impulse weights
- ``K`` is the symmetric truncation lead/lag length (`12` quarterly, `36` monthly), losing ``2K`` endpoint observations (`valid_range = (K+1):(T_obs-K)`)

For full-sample frequency-domain isolation with no endpoint trimming, [`filter_bandpass`](@ref) applies a brick-wall FFT mask over radian frequencies ``[f_{\text{low}}, f_{\text{high}}] \subseteq [0, \pi]`` (see [Autocorrelation & Spectral Analysis](@ref spectral) for exact filter transfer functions). Multi-series containers support per-variable filtering and common-range alignment via [`apply_filter`](@ref):

```@example filters_seas
bp_sim = filter_bandpass(y_sim, 2π / 32, 2π / 6)
td = TimeSeriesData(hcat(y_sim, sim_tc.trend .+ 0.5 .* sim_tc.cycle);
                    varnames=["y1", "y2"])
td_filt = apply_filter(td, [(:hp, :cycle), (:hamilton, :cycle)])
(bp_corr = round(cor(cycle(bp_sim), sim_tc.cycle); digits=3),
 aligned_rows = nobs(td_filt),
 hp_len = length(cycle(hp_q)),
 ham_valid = filter_hamilton(y_sim).valid_range)
```

`apply_filter` accepts a single filter symbol (`:hp`, `:hamilton`, `:beveridge_nelson`, `:baxter_king`, `:boosted_hp`, `:x13`, `:bandpass`), a per-variable vector of symbols, pre-computed filter results (for mixing filter-specific keywords across columns), or `(filter, component)` tuples, plus `nothing` for pass-through columns, trimming all columns to the intersection of their valid ranges.

![Hamilton regression filter decomposition](assets/plots/filter_hamilton.svg)
![Hamilton regression filter decomposition (dark)](assets/plots/filter_hamilton_dark.svg)

![Baxter-King symmetric band-pass filter decomposition](assets/plots/filter_bk.svg)
![Baxter-King symmetric band-pass filter decomposition (dark)](assets/plots/filter_bk_dark.svg)

### Permanent–Transitory Decomposition: Beveridge–Nelson & Correlated UC

For an ``I(1)`` series whose first difference admits a stationary Wold representation ``\Delta y_t = \mu + \psi(L)\varepsilon_t``, [`filter_beveridge_nelson`](@ref) decomposes ``y_t = \tau_t + c_t`` into a random-walk-with-drift permanent trend and a stationary transitory cycle [beveridge_nelson1981](@cite):

```math
\tau_t = \lim_{h \to \infty} \mathbb{E}_t[y_{t+h} - h\mu] = y_t + \sum_{j=1}^{\infty} \psi_j^* \varepsilon_{t-j+1}, \qquad \psi_j^* = \sum_{i=j}^{\infty} \psi_i
```

where:
- ``\mu = \mathbb{E}[\Delta y_t]`` is the estimated drift and ``\psi(1) = 1 + \sum_{j=1}^{\infty} \psi_j`` is the long-run multiplier
- ``c_t = -\sum_{j=1}^{\infty} \psi_j^* \varepsilon_{t-j+1}`` is the transitory component, computed by truncating at `max_terms` from an automatically selected (`p=:auto, q=:auto`) or manually specified ARMA fit to ``\Delta y_t``

Setting `method=:statespace` estimates the Morley–Nelson–Zivot correlated unobserved-components (UC) state-space model [morley_nelson_zivot2003](@cite) via prediction-error maximum likelihood and extracts smoothed states via the Rauch–Tung–Striebel Kalman smoother: ``y_t = \tau_t + c_t``, ``\tau_t = \mu + \tau_{t-1} + \eta_t``, ``\phi(L) c_t = \varepsilon_t`` (AR order `cycle_order` ``\in \{1, 2\}``), with unconstrained innovation correlation ``\rho = \operatorname{Corr}(\eta_t, \varepsilon_t) \in (-1, 1)``.

```@example filters_seas
bn_arima = filter_beveridge_nelson(y_sim; method=:arima, p=2, q=0)
bn_uc    = filter_beveridge_nelson(y_sim; method=:statespace, cycle_order=2)
(arima_lrm = round(bn_arima.long_run_multiplier; digits=3),
 arima_cstd = round(std(cycle(bn_arima)); digits=3),
 uc_drift = round(bn_uc.drift; digits=4),
 uc_cstd = round(std(cycle(bn_uc)); digits=3))
```

Notice that `method=:arima` produces a volatile permanent component whenever ``\psi(1) \neq 1``, whereas allowing nonzero trend–cycle shock correlation in `method=:statespace` reconciles the Beveridge–Nelson and unobserved-components cycles [morley_nelson_zivot2003](@cite).

### Pure-Julia Seasonal Adjustment: X-13ARIMA-SEATS

[`filter_x13`](@ref) implements a zero-external-dependency, pure-Julia port of the U.S. Census Bureau X-13ARIMA-SEATS framework [findley1998](@cite), [gomez_maravall1996](@cite), [dagum_bianconcini2016](@cite) inside the internal `X13` submodule. On every call it selects the pre-transformation (level vs. log via Jacobian-adjusted AICC), identifies and estimates a seasonal regARIMA model with optional calendar regressors (`trading_day`, `easter`) and automatic AO/LS/TC outlier detection, and computes both the **SEATS** canonical spectral decomposition (`method=:seats`) and the **X-11** iterative moving-average decomposition (`method=:x11`):

```math
y_t = T_t + S_t + I_t \quad (\text{additive, } \texttt{transform=:none}), \qquad y_t = T_t \cdot S_t \cdot I_t \quad (\text{multiplicative, } \texttt{transform=:log})
```

where:
- ``T_t`` is the trend-cycle component (`trend(r)`)
- ``S_t`` is the seasonal component (`seasonal(r)`) at period `frequency` (`4` quarterly or `12` monthly)
- ``I_t`` is the irregular component (`r.irregular`, also returned by `cycle(r)`), and the seasonally adjusted series `adjusted(r)` is ``T_t + I_t`` (additive) or ``y_t / S_t`` (multiplicative)

```@example filters_seas
r_x11 = filter_x13(airline; frequency=12, method=:x11)
(seats_order = r_seats.arima_order,
 seats_transform = r_seats.transform,
 x11_seas_range = (round(minimum(seasonal(r_x11)); digits=3),
                   round(maximum(seasonal(r_x11)); digits=3)),
 x11_irreg_std = round(std(r_x11.irregular); digits=4),
 x11_sa_end = round(adjusted(r_x11)[end]; digits=1))
```

On the airline passengers series [box_jenkins1970](@cite), the multiplicative log decomposition produces seasonal factors oscillating between roughly ``0.79`` in November and ``1.27`` in July while the irregular component accounts for under 2% month-to-month variation.

![X-13ARIMA-SEATS decomposition of Box-Jenkins airline passengers](assets/plots/x13_decomp.svg)
![X-13ARIMA-SEATS decomposition of Box-Jenkins airline passengers (dark)](assets/plots/x13_decomp_dark.svg)

## Options

### Trend-Cycle Filters & `apply_filter`

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lambda` | `Real` | `1600` (`T(1600)`) | HP / boosted HP curvature penalty (`6.25` annual, `1600` quarterly, `129600` monthly) |
| `stopping` | `Symbol` | `:bic` | Boosted HP stopping rule: `:bic` (Phillips–Shi IC), `:adf` (unit-root test), or `:fixed` |
| `max_iter` | `Int` | `100` | Maximum boosting iterations in `filter_boosted_hp` |
| `alpha` | `Real` | `0.05` | Significance level in `(0, 1)` for `stopping=:adf` |
| `h` | `Int` | `8` | Forecast horizon in `filter_hamilton` (`8` quarterly, `24` monthly) |
| `p` | `Union{Int,Symbol}` | `4` (`filter_hamilton`), `:auto` (`filter_beveridge_nelson`) | Lag order in `filter_hamilton`, or AR order for ``\Delta y`` in `filter_beveridge_nelson` |
| `q` | `Union{Int,Symbol}` | `:auto` | MA order for ``\Delta y`` in `filter_beveridge_nelson` (`:auto` selects via `auto_arima`) |
| `method` | `Symbol` | `:arima` | Decomposition backend in `filter_beveridge_nelson`: `:arima` or `:statespace` (correlated UC) |
| `max_terms` | `Int` | `500` | MA(``\infty``) truncation horizon for ``\psi_j^*`` weights in `filter_beveridge_nelson` |
| `cycle_order` | `Int` | `2` | Cyclical AR order (`1` or `2`) when `method=:statespace` |
| `pl` | `Int` | `6` | Minimum oscillation period passed by `filter_baxter_king` (`>= 2`) |
| `pu` | `Int` | `32` | Maximum oscillation period passed by `filter_baxter_king` (`> pl`) |
| `K` | `Int` | `12` | Symmetric truncation length in `filter_baxter_king` (loses ``2K`` observations) |
| `component` | `Symbol` | `:cycle` | Component extracted by `apply_filter` (`:cycle` or `:trend`) |
| `vars` | `Union{Nothing,AbstractVector}` | `nothing` | Subset of column names/indices to filter in `apply_filter` (`nothing` filters all) |

### X-13ARIMA-SEATS (`filter_x13`)

| Keyword | Type | Default | Description |
|---|---|---|---|
| `frequency` | `Int` | `12` | Seasonal frequency: `12` (monthly) or `4` (quarterly); requires ``T \ge 3 \times \text{frequency}`` |
| `method` | `Symbol` | `:seats` | Reported decomposition: `:seats` (canonical ARIMA signal extraction) or `:x11` (iterative MA) |
| `start` | `Tuple{Int,Int}` | `(1, 1)` | Calendar start date `(year, period)` used when constructing calendar regressors |
| `transform` | `Symbol` | `:auto` | Pre-transformation: `:auto` (Jacobian-adjusted AICC), `:log`, or `:none` |
| `model` | `Union{Symbol,NTuple{6,Int}}` | `:auto` | `:auto` for TRAMO-style identification or explicit `(p, d, q, P, D, Q)` tuple |
| `trading_day` | `Bool` | `false` | Include 6 contrast trading-day calendar regressors in the regARIMA step |
| `easter` | `Bool` | `false` | Include moving Easter holiday regressor in the regARIMA step |
| `easter_window` | `Int` | `8` | Pre-Easter holiday window length in days when `easter=true` |
| `outliers` | `Bool` | `true` | Automatically detect and adjust AO, LS, and TC outliers |
| `critical_value` | `Float64` | `0.0` | Outlier ``t``-statistic threshold (`0.0` uses the sample-size-adaptive default) |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels stored on `X13FilterResult` |

## Stored Results

All filter results subtype `AbstractFilterResult` and support `trend`, `cycle`, `report`, and `plot_result`.

| Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `HPFilterResult{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `lambda::T`, `T_obs::Int` | `trend`, `cycle`, `report`, `plot_result` |
| `BoostedHPFilterResult{T}` | `trend`, `cycle`, `lambda`, `iterations::Int`, `stopping::Symbol`, `bic_path::Vector{T}`, `adf_pvalues::Vector{T}`, `T_obs::Int` | `trend`, `cycle`, `report`, `plot_result` |
| `HamiltonFilterResult{T}` | `trend`, `cycle`, `beta::Vector{T}`, `h::Int`, `p::Int`, `T_obs::Int`, `valid_range::UnitRange{Int}` | `trend`, `cycle`, `report`, `plot_result` |
| `BaxterKingFilterResult{T}` | `cycle`, `trend`, `weights::Vector{T}`, `pl::Int`, `pu::Int`, `K::Int`, `T_obs::Int`, `valid_range::UnitRange{Int}` | `trend`, `cycle`, `report`, `plot_result` |
| `BeveridgeNelsonFilterResult{T}` | `trend`, `cycle`, `drift::T`, `long_run_multiplier::T`, `arima_order::Tuple{Int,Int,Int}`, `T_obs::Int` | `trend`, `cycle`, `report`, `plot_result` |
| `BandpassFilterResult{T}` | `trend::Vector{T}`, `cycle::Vector{T}`, `f_low::T`, `f_high::T`, `T_obs::Int` | `trend`, `cycle`, `show`, `plot_result` |
| `X13FilterResult{T}` | `trend`, `seasonal`, `irregular`, `adjusted`, `original`, `method`, `arima_order::NTuple{6,Int}`, `frequency`, `transform`, `sigma2`, `aic`, `n_outliers`, `T_obs`, `dates` | `trend`, `cycle` (returns `irregular`), `seasonal`, `adjusted`, `report`, `plot_result` |

## Methods & Formulas

### Banded `LDLᵀ` HP Solver & Phillips–Shi Stopping

[`filter_hp`](@ref) avoids dense ``T \times T`` solves and external sparse-factorization overhead by solving the symmetric positive-definite pentadiagonal system ``(I + \lambda D_2' D_2)\tau = y`` directly via a pure-Julia ``O(T)`` banded ``LDL'`` factorization. Internal elimination accumulates in `promote_type(T, Float64)` so ill-conditioned monthly penalties (``\lambda = 129600``, condition number ``\approx 2 \times 10^6``) maintain full accuracy even on `Float32` inputs while preserving `BigFloat` precision natively.

In [`filter_boosted_hp`](@ref), the sparse pentadiagonal penalty is Cholesky-factored once and reused at every iteration. The Phillips–Shi information criterion scores iteration ``r`` as ``\mathrm{IC}(r) = \operatorname{Var}(c^{(r)}) / \operatorname{Var}(c^{(1)}) + (\log T / \operatorname{tr}(I - S)) \operatorname{tr}(B_r)``, where ``B_r = I - (I - S)^r`` and eigenvalues of ``I - S`` are computed once from ``1 - 1/e_i(I + \lambda D_2' D_2)``. For `stopping=:adf`, an Augmented Dickey–Fuller test with trend (`lags = floor(Int, (T-1)^(1/3))`) terminates at the first iteration rejecting a unit root at level `alpha`.

### Correlated UC State-Space & Pure-Julia X-13 Pipeline

Under `filter_beveridge_nelson(...; method=:statespace)`, the trend and AR(``k``) cycle form a ``(1+k)``-state system initialized with diffuse trend variance ``10^6`` and stationary Lyapunov cycle covariance; parameters ``(\mu, \phi, \log\sigma_\eta^2, \log\sigma_\varepsilon^2, \operatorname{atanh}\rho)`` are estimated via Nelder–Mead MLE over the consolidated scalar Kalman kernel and extracted with the RTS backward smoother.

Inside [`filter_x13`](@ref), the `X13` engine forecasts and backcasts the regARIMA-adjusted series by one seasonal cycle to mitigate endpoint bias, then runs both: (1) **X-11** iterative Henderson trend filters and seasonal moving averages with sigma-limit extreme-value downweighting, and (2) **SEATS** partial-fraction spectral factorization allocating minimum-variance canonical noise to the irregular component via Wiener–Kolmogorov symmetric filters.

### Typed Error Diagnostics

- `ArgumentError`: raised for insufficient sample length (`T < 3` for HP/bHP, `T < h + p + 1` for Hamilton, `T <= 2K` for Baxter–King, `T < 10` for BN, `T < 3 * frequency` for X-13), negative `lambda`, invalid frequency (`frequency ∉ (4, 12)`), invalid period/cutoff ordering (`pu <= pl`, `f_low >= f_high`), or unrecognized `Symbol` options.
- `DataValidationError`: raised by `apply_filter` when heterogeneous per-variable filter specs produce an empty common valid-range intersection.
- `ConvergenceError`: raised by `filter_x13` if neither SEATS nor X-11 yields a valid decomposition.

## References

- [baxter_king1999](@cite)
- [beveridge_nelson1981](@cite)
- [box_jenkins1970](@cite)
- [dagum_bianconcini2016](@cite)
- [dickey_fuller1979](@cite)
- [findley1998](@cite)
- [gomez_maravall1996](@cite)
- [hamilton2018filter](@cite)
- [hodrick_prescott1997](@cite)
- [mei_phillips_shi2024](@cite)
- [morley_nelson_zivot2003](@cite)
- [phillips_shi2021](@cite)

**See also:** [Autocorrelation & Spectral Analysis](@ref spectral), [ARIMA & Structural State-Space Models](@ref arima_statespace), [Unit Root Tests](@ref unit_root), [Datasets & Transformations](@ref datasets_transforms), [Visualization](@ref visualization), [API Reference](@ref api_page).

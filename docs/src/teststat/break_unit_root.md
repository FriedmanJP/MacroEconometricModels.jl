# [Break-Robust Unit Root Tests](@id break_unit_root)

Unmodeled structural shifts, gradual regime transitions, and seasonal cycles bias classical unit-root tests toward falsely failing to reject a unit root. This page documents single-break endogenous testing (`test_za`), minimum-LM tests with zero, one, or two breaks under the null (`test_lm_unitroot`), two-break ADF testing (`test_adf_2break`), Fourier smooth-break unit-root and stationarity tests (`test_fourier_adf`, `test_fourier_kpss`), and seasonal-frequency unit-root testing (`test_hegy`).

```@setup break_unit_root
using MacroEconometricModels, Statistics

nile = load_example(:nile)
y_nile = to_vector(nile)
nile_dates = [string(1870 + t) for t in 1:length(y_nile)]

qd = load_example(:fred_qd)
lgdp = log.(filter(!isnan, to_vector(qd, "GDPC1")))
term_spread = filter(!isnan, to_vector(qd, "GS10TB3Mx"))

md = load_example(:fred_md)
fx_uk = filter(!isnan, to_vector(md, "EXUSUKx"))

# BEA NIPA Table 8.1.6 quarterly Not-Seasonally-Adjusted real GDP (2002Q1..2025Q4, T = 96)
nsa_q = load_example(:us_nsa_q)
y_gdp_nsa = log.(to_vector(nsa_q, "ND000334Q"))
```

## Syntax

```julia
# Endogenous single-break and two-break unit-root tests
r_za   = test_za(y; trend=:both, trim=0.15, lags=:aic, max_lags=nothing, outlier=:io, dates=nothing)
r_lm   = test_lm_unitroot(y; breaks=0, trend=:level, lags=:aic, max_lags=nothing, trim=0.15, dates=nothing)
r_2b   = test_adf_2break(y; trend=:level, lags=:aic, max_lags=nothing, trim=0.10, dates=nothing)

# Fourier smooth-break unit-root and stationarity tests
r_fadf = test_fourier_adf(y; trend=:constant, fmax=3, lags=:aic, max_lags=nothing, trim=0.0)
r_fkps = test_fourier_kpss(y; trend=:constant, fmax=3, bandwidth=nothing)

# Seasonal-frequency unit-root test (quarterly or monthly)
r_hegy = test_hegy(y; frequency=4, trend=:const_trend_seas, lags=:auto)
```

## Quick Start

Test the annual Aswan Nile River flow series (`:nile`, 1871–1970, featuring the 1898 Aswan Dam regime shift) for a unit root with an endogenous level break using `test_za`:

```@example break_unit_root
r_za = test_za(y_nile; trend=:constant, lags=:aic, dates=nile_dates)
report(r_za)
```

Cross-check the same series with the minimum-LM test allowing one break under both the null and alternative hypotheses:

```@example break_unit_root
r_lm = test_lm_unitroot(y_nile; breaks=1, trend=:level, lags=:aic)
report(r_lm)
```

Screen BEA quarterly not-seasonally-adjusted log real GDP (`ND000334Q` from `:us_nsa_q` [census_bea_nsa](@cite)) for zero, Nyquist, and complex-conjugate seasonal unit roots with `test_hegy`:

```@example break_unit_root
r_hegy = test_hegy(y_gdp_nsa; frequency=4, trend=:const_trend_seas, lags=:auto)
report(r_hegy)
```

## Model Specification

In the Zivot–Andrews endogenous-break test [zivot_andrews1992](@cite), candidate break dates ``T_B \in [\lceil \text{trim}\cdot T\rceil, \lfloor (1-\text{trim})T\rfloor]`` are searched to minimize the unit-root ``t``-statistic on ``\gamma = \rho - 1`` under an innovational outlier (`outlier=:io`) or two-step additive outlier (`outlier=:ao`) specification:

```math
\Delta y_t = \mu + \beta t + \theta DU_t(T_B) + \phi DT_t(T_B) + \gamma y_{t-1} + \sum_{j=1}^{p} \delta_j \Delta y_{t-j} + \varepsilon_t
```

where:
- ``DU_t(T_B) = \mathbf{1}\{t > T_B\}`` is a level-shift dummy included under `trend=:constant` and `trend=:both`
- ``DT_t(T_B) = (t - T_B)\mathbf{1}\{t > T_B\}`` is a slope-shift dummy included under `trend=:trend` and `trend=:both`
- ``\text{ZA} = \inf_{T_B} t_{\hat{\gamma}}(T_B)`` minimizes the ADF ``t``-ratio across all trimmed break dates

When breaks occur smoothly rather than as abrupt step functions, Fourier unit-root tests (Enders and Lee 2012) and Fourier stationarity tests (Becker, Enders, and Lee 2006) augment the deterministic component with a single low-frequency trigonometric pair ``k \in \{1, \dots, f_{\max}\}``, while `test_hegy` [hegy1990](@cite), [beaulieu_miron1993](@cite) factors the seasonal difference operator ``(1 - L^s)`` into orthogonal frequency components:

```math
\Delta y_t = d_t'\beta + \alpha_1 \sin\!\left(\frac{2\pi k t}{T}\right) + \alpha_2 \cos\!\left(\frac{2\pi k t}{T}\right) + \gamma y_{t-1} + \sum_{j=1}^{p} \delta_j \Delta y_{t-j} + \varepsilon_t
```

where:
- ``k \in \{1, \dots, f_{\max}\}`` is the integer Fourier frequency chosen by minimizing regression sum of squared residuals
- ``\alpha_1, \alpha_2`` are the trigonometric loadings tested jointly by the auxiliary ``F``-statistic `f_statistic`
- ``\gamma`` is evaluated against frequency-specific critical values once the Fourier ``F``-test confirms smooth nonlinearity

## Empirical Usage

### Endogenous Break Testing on the Nile Series

Standard ADF tests often confuse a permanent mean shift in a stationary series with a stochastic random walk. On `:nile`, `test_za` with `trend=:constant` pinpoints the 1898 construction of the first Aswan Dam and rejects the unit-root null at the 1% level. Comparing the additive-outlier two-step variant (`outlier=:ao`) verifies that the conclusion does not depend on immediate versus gradual break dynamics:

```@example break_unit_root
r_za_ao = test_za(y_nile; trend=:constant, lags=:aic, outlier=:ao, dates=nile_dates)
report(r_za_ao)
```

Unlike Zivot–Andrews, which excludes breaks from the null distribution, the Schmidt–Phillips (1992) and Lee–Strazicich (2003, 2013) LM procedure (`test_lm_unitroot`) allows breaks under both ``H_0`` and ``H_1``, avoiding spurious rejections caused by a break in a true unit-root process. Allowing two breaks on U.S. log real GDP (`GDPC1` from FRED-QD) via `test_adf_2break` (Narayan and Popp 2010) with `lags=2` searches jointly over admissible pairs ``(T_{B1}, T_{B2})`` at the default `trim=0.10`:

```@example break_unit_root
r_2b = test_adf_2break(lgdp; trend=:both, lags=2, trim=0.10)
report(r_2b)
```

### Smooth Fourier Break Testing

When structural evolution is gradual, sharp-break dummy tests can misplace break dates and lose power. `test_fourier_adf` and `test_fourier_kpss` approximate unknown smooth shifts without choosing the number or location of breaks. Applying both tests to the U.S. 10-year minus 3-month Treasury term spread (`GS10TB3Mx` from `:fred_qd` [mccracken_ng2020](@cite)) checks mean reversion around low-frequency policy cycles, while testing the monthly U.S./U.K. exchange rate (`EXUSUKx` from `:fred_md` [mccracken_ng2016](@cite)) illustrates persistent nonstationary swings:

```@example break_unit_root
r_fadf = test_fourier_adf(term_spread; trend=:constant, fmax=3, lags=:aic)
report(r_fadf)
```

```@example break_unit_root
r_fkps = test_fourier_kpss(term_spread; trend=:constant, fmax=3)
report(r_fkps)
```

```@example break_unit_root
r_fadf_fx = test_fourier_adf(fx_uk; trend=:constant, fmax=3, lags=:aic)
report(r_fadf_fx)
```

### Seasonal Frequency Unit Roots

For unadjusted quarterly (`frequency=4`) or monthly (`frequency=12`) series, `test_hegy` tests unit roots separately at the zero frequency (``\pi_1``), the Nyquist frequency ``\pi`` (``\pi_2``), and every complex-conjugate seasonal harmonic pair via joint ``F``-tests (`pair_F`, `F_seasonal`, and `F_all`). On quarterly log NSA real GDP (`ND000334Q`), checking the first-differenced series contrasts zero-frequency integration against seasonal-frequency dynamics:

```@example break_unit_root
r_hegy_d = test_hegy(diff(y_gdp_nsa); frequency=4, trend=:const_seas, lags=:auto)
report(r_hegy_d)
```

When `t_zero` fails to reject in log levels but rejects after first differencing, while seasonal frequency statistics reject in levels, deterministic seasonal dummies suffice rather than seasonal differencing ``(1 - L^4)``.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:both` (`test_za`), `:level` (`test_lm_unitroot`, `test_adf_2break`), `:constant` (Fourier), `:const_trend_seas` (`test_hegy`) | Deterministic specification matching each test's valid domain (`:constant`/`:trend`/`:both` for `test_za`, `:level`/`:both` for `test_lm_unitroot` and `test_adf_2break`, `:constant`/`:trend` for Fourier, or `:none`/`:constant`/`:const_seas`/`:const_trend`/`:const_trend_seas` for `test_hegy`). |
| `lags` | `Union{Int,Symbol}` | `:aic` (`:auto` for `test_hegy`) | Augmenting lag order or automatic IC selection (`:aic`, `:bic`, `:hqic`, or `:auto`). |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Ceiling for IC lag selection (defaults to ``\lfloor 12(T/100)^{1/4}\rfloor``). |
| `trim` | `Real` | `0.15` (`0.10` for `test_adf_2break`, `0.0` for `test_fourier_adf`) | Endpoint trimming fraction excluding boundary observations from break grids. |
| `outlier` | `Symbol` | `:io` | Break dynamics in `test_za`: `:io` (innovational outlier) or `:ao` (two-step additive outlier). |
| `breaks` | `Int` | `0` | Number of structural breaks permitted in `test_lm_unitroot` (`0`, `1`, or `2`). |
| `fmax` | `Int` | `3` | Maximum integer Fourier frequency (`1..5` for `test_fourier_adf`; capped at `3` for `test_fourier_kpss`). |
| `bandwidth` | `Union{Int,Nothing}` | `nothing` | Bartlett kernel bandwidth for `test_fourier_kpss` (`nothing` selects automatically). |
| `frequency` | `Int` | `4` | Seasonal periodicity for `test_hegy`: `4` (quarterly) or `12` (monthly). |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional observation date labels stored on `ZAResult`, `LMUnitRootResult`, and `ADF2BreakResult`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `ZAResult{T}` | `statistic::T`, `pvalue::T`, `break_index::Int`, `break_fraction::T`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `lags::Int`, `nobs::Int`, `dates::Union{Nothing,Vector{String}}` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `LMUnitRootResult{T}` | `statistic::T`, `pvalue::T`, `breaks::Int`, `break_dates::Vector{Int}`, `break_fractions::Vector{T}`, `lags::Int`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `nobs::Int` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `ADF2BreakResult{T}` | `statistic::T`, `pvalue::T`, `break1::Int`, `break2::Int`, `break1_fraction::T`, `break2_fraction::T`, `lags::Int`, `model::Symbol`, `critical_values::Dict{Int,T}`, `nobs::Int`, `dates::Union{Nothing,Vector{String}}` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `FourierADFResult{T}` | `statistic::T`, `pvalue::T`, `frequency::Int`, `f_statistic::T`, `f_pvalue::T`, `lags::Int`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `f_critical_values::Dict{Int,T}`, `nobs::Int` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `FourierKPSSResult{T}` | `statistic::T`, `pvalue::T`, `frequency::Int`, `f_statistic::T`, `f_pvalue::T`, `regression::Symbol`, `critical_values::Dict{Int,T}`, `f_critical_values::Dict{Int,T}`, `bandwidth::Int`, `nobs::Int` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `HEGYResult{T}` | `frequency::Int`, `deterministic::Symbol`, `lags::Int`, `pi_coefs::Vector{T}`, `t_zero::T`, `t_nyquist::T`, `pair_freqs::Vector{T}`, `pair_F::Vector{T}`, `F_seasonal::T`, `F_all::T`, `nobs::Int` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |

## Methodology

### Break-Grid Critical Values

`test_za` evaluates every trimmed candidate break date using QR least squares and interpolates [zivot_andrews1992](@cite) critical values. `test_lm_unitroot` detrends the series in first differences using the LM score principle so nuisance shift parameters cancel under the null, interpolating ``1/T``-adjusted critical values calibrated to the implemented break-search design (`trim=0.15`). `test_adf_2break` enforces minimum inter-break spacing across candidate pairs ``(T_{B1}, T_{B2})`` and evaluates ``1/T``-interpolated critical values (`trim=0.10`).

### Trigonometric Frequency Selection

Both Fourier procedures search ``k \in \{1, \dots, f_{\max}\}`` by minimizing SSR and report the auxiliary ``F``-test for ``\alpha_1 = \alpha_2 = 0``; when the trigonometric terms are statistically insignificant, revert to standard `test_adf` or `test_kpss` [dickey_fuller1979](@cite), [kpss1992](@cite) to preserve power.

### Seasonal Filter Orthogonalization

`test_hegy` constructs the exact orthogonal seasonal filter transforms of [hegy1990](@cite) for quarterly series and [beaulieu_miron1993](@cite) for monthly series so zero, Nyquist, and harmonic roots are tested independently [hamilton1994](@cite).

### Error Diagnostics

- `ArgumentError`: raised for invalid `trend`, `outlier`, `breaks` (must be `0`, `1`, or `2`), `fmax`, or `frequency` (must be `4` or `12`) values, out-of-range `trim`, constant series, non-finite entries, or short samples (`n < 50` for break and Fourier tests).
- `SingularSystemError <: MacroModelError`: raised if every candidate break or lag regression in the search grid is rank deficient.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Classical Unit Root Tests](@ref classical_unit_root), [Multiple Structural Break Dating](@ref multiple_break_dating), [Parameter Instability Tests](@ref parameter_stability), [Regime-Shift Cointegration Tests](@ref regime_shift_cointegration), [Hypothesis Testing API](@ref api_teststat).

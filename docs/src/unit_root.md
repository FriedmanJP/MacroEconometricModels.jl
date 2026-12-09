# [Unit Root, Long-Memory & Bubble Tests](@id unit_root)

Pre-estimation integration analysis determines whether a univariate series is stationary ``I(0)``, contains a stochastic unit root ``I(1)``, exhibits fractional long memory ``I(d)``, carries seasonal unit roots, or undergoes mildly explosive rational bubbles. This page documents classical unit-root and stationarity tests (`test_adf`, `test_pp`, `test_kpss`, `test_dfgls`, `test_ers`, `test_ng_perron`), batch summaries and companion-matrix VAR stationarity (`unit_root_summary`, `test_all_variables`, `is_stationary`, `stationarity_summary`), structural-break and smooth-Fourier tests (`test_za`, `test_lm_unitroot`, `test_adf_2break`, `test_fourier_adf`, `test_fourier_kpss`), seasonal frequency tests (`test_hegy`), semiparametric long-memory and variance-ratio tests (`test_gph`, `test_local_whittle`, `test_variance_ratio`), and right-tailed bubble monitoring (`test_sadf`, `test_gsadf`).

```@setup unit_root
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202613)

T = 120
y_rw = cumsum(randn(rng, T))

y_ar = zeros(T)
for t in 2:T
    y_ar[t] = 0.5 * y_ar[t - 1] + randn(rng)
end

y_brk = vcat(0.4 .* randn(rng, 50), 3.0 .+ 0.4 .* randn(rng, 50))
y_2brk = vcat(0.4 .* randn(rng, 35), 2.5 .+ 0.4 .* randn(rng, 35), -1.0 .+ 0.4 .* randn(rng, 30))

t_grid = collect(1:100)
y_smooth = 1.5 .* sin.(2π .* t_grid ./ 100) .+ 0.4 .* randn(rng, 100)

T_q = 80
seas_pattern = [1.0, -0.5, -0.8, 0.3]
y_seas = [seas_pattern[mod1(t, 4)] + 0.3 * randn(rng) for t in 1:T_q]

# Compact 60-period series with a mildly explosive bubble episode in t = 38:50
T_bub = 60
y_bub = zeros(T_bub)
y_bub[1] = 10.0
for t in 2:T_bub
    if 38 <= t <= 50
        y_bub[t] = 1.07 * y_bub[t - 1] + 0.25 * randn(rng)
    elseif t == 51
        y_bub[t] = y_bub[37] + 0.25 * randn(rng)
    else
        y_bub[t] = y_bub[t - 1] + 0.25 * randn(rng)
    end
end

Y_var = hcat(diff(y_rw), y_ar[2:end])
m_var = estimate_var(Y_var, 1)
```

## Syntax

```julia
# Classical unit root & stationarity tests
r_adf  = test_adf(y; lags=:aic, max_lags=nothing, trend=:constant)
r_pp   = test_pp(y; trend=:constant, bandwidth=:auto)
r_kpss = test_kpss(y; trend=:constant, bandwidth=:auto)
r_gls  = test_dfgls(y; trend=:constant, lags=:aic, max_lags=nothing)
r_ers  = test_ers(y; trend=:constant)
r_np   = test_ng_perron(y; trend=:constant)

# Batch helpers & VAR companion-matrix stability
ur_sum = unit_root_summary(y; tests=[:adf, :kpss, :pp], trend=:constant)
ur_all = test_all_variables(Y; test=:adf, trend=:constant)
ok     = is_stationary(model::VARModel)            # Bool (also DynamicFactorModel, PVARModel)
st_sum = stationarity_summary(model::VARModel)     # VARStationarityResult

# Structural-break & Fourier smooth-break tests
r_za   = test_za(y; trend=:both, trim=0.15, lags=:aic, max_lags=nothing, outlier=:io, dates=nothing)
r_lm   = test_lm_unitroot(y; breaks=0, trend=:level, lags=:aic, max_lags=nothing, trim=0.15)
r_2b   = test_adf_2break(y; trend=:level, lags=:aic, max_lags=nothing, trim=0.10, dates=nothing)
r_fadf = test_fourier_adf(y; trend=:constant, fmax=3, lags=:aic, max_lags=nothing, trim=0.15)
r_fkps = test_fourier_kpss(y; trend=:constant, fmax=3, bandwidth=nothing)

# Seasonal, long-memory, variance-ratio & explosive bubble tests
r_hegy = test_hegy(y; frequency=4, trend=:const_trend_seas, lags=:auto)
r_gph  = test_gph(y; m=:default, trim=0)
r_lw   = test_local_whittle(y; m=:default, max_iter=1000)
r_vr   = test_variance_ratio(y; q=[2, 4, 8, 16], method=:lomackinlay, n_boot=0,
                             robust=true, boot_weights=:rademacher, seed=nothing,
                             rng=Random.default_rng())
r_sadf = test_sadf(y; r0=:auto, lags=0, n_sim=999, cv=:asymptotic, seed=nothing,
                   rng=Random.default_rng(), dates=nothing)
r_gsdf = test_gsadf(y; r0=:auto, lags=0, n_sim=999, cv=:asymptotic, seed=nothing,
                    rng=Random.default_rng(), dates=nothing)
```

## Quick Start

Confirm a stochastic unit root by pairing `test_adf` (null of unit root) with `test_kpss` (null of stationarity) on the synthetic random walk `y_rw`:

```@example unit_root
report(test_adf(y_rw; trend=:constant, lags=:aic))
```

```@example unit_root
report(test_kpss(y_rw; trend=:constant))
```

Combine classical tests into a single decision with `unit_root_summary`, screen a matrix column-by-column with `test_all_variables`, and inspect multivariate VAR companion stability via `is_stationary::Bool` and `stationarity_summary`:

```@example unit_root
s_rw = unit_root_summary(y_rw; tests=[:adf, :kpss, :pp])
all_p = [round(r.pvalue; digits=4) for r in test_all_variables(hcat(y_rw, y_ar); test=:adf)]
(conclusion = s_rw.conclusion, col_pvalues = all_p,
 var_stationary = is_stationary(m_var),
 max_eig = round(stationarity_summary(m_var).max_modulus; digits=4))
```

## Specification & Usage

### Classical & GLS-Detrended Unit Root Tests

The Augmented Dickey–Fuller regression [dickey_fuller1979](@cite) tests ``H_0\colon \gamma = 0`` (unit root) against ``H_1\colon \gamma < 0`` (stationarity), while the Kwiatkowski–Phillips–Schmidt–Shin test [kpss1992](@cite) reverses the null to ``H_0\colon \sigma_\eta^2 = 0`` (stationarity):

```math
\Delta y_t = d_t'\beta + \gamma y_{t-1} + \sum_{j=1}^{p} \delta_j \Delta y_{t-j} + \varepsilon_t, \qquad \text{KPSS} = \frac{1}{T^2 \hat{\omega}^2} \sum_{t=1}^{T} S_t^2
```

where:
- ``\Delta y_t = y_t - y_{t-1}`` is the first difference and ``d_t`` holds the deterministic terms (`:none`, `:constant`, or `:trend`)
- ``\gamma = \rho - 1`` is the unit-root slope tested via ``t_\gamma = \hat{\gamma}/\text{se}(\hat{\gamma})`` against lag-adjusted response surfaces [mackinnon2010](@cite)
- ``p`` is the augmenting lag order selected automatically (`:aic`, `:bic`, `:hqic`) or supplied as an integer
- ``S_t = \sum_{s=1}^t \hat{e}_s`` is the partial sum of detrended residuals and ``\hat{\omega}^2`` is the Bartlett-kernel long-run variance [newey_west1987](@cite)

To improve power near the unit circle and reduce finite-sample size distortion, `test_pp` [phillips_perron1988](@cite) applies a nonparametric long-run variance correction, while `test_dfgls`, `test_ers` [ers1996](@cite), and `test_ng_perron` [ng_perron2001](@cite) apply local-to-unity GLS quasi-differencing (``\bar{c} = -7`` for `:constant`, ``\bar{c} = -13.5`` for `:trend`).

```@example unit_root
r_gls = test_dfgls(y_ar; trend=:constant, lags=:aic)
r_ers = test_ers(y_ar; trend=:constant)
r_np  = test_ng_perron(y_ar; trend=:constant)
r_pp  = test_pp(y_ar; trend=:constant)
report(r_gls)
```

```@example unit_root
(pp_p = round(r_pp.pvalue; digits=4),
 ers_PT = round(r_ers.P_T; digits=4),
 ers_p = round(r_ers.pvalue; digits=4),
 np_MZt = round(r_np.MZt; digits=4))
```

On the stationary AR(1) series `y_ar`, `test_dfgls`, `test_pp`, `test_ers`, and `test_ng_perron` all reject the unit-root null cleanly (`pvalue < 0.01`), and `test_ers(y; trend=:constant).P_T` agrees identically with `test_dfgls(y; trend=:constant).pt_statistic`.

### Structural-Break, Smooth-Fourier & Seasonal Tests

Unmodeled structural shifts bias standard unit-root tests toward non-rejection. `test_za` [zivot_andrews1992](@cite) searches endogenously for one break under the alternative (`outlier=:io` or `:ao`), `test_lm_unitroot` implements the Schmidt–Phillips (1992) and Lee–Strazicich (2003, 2013) minimum-LM test with 0, 1, or 2 breaks permitted under ``H_0``, and `test_adf_2break` searches over admissible break pairs following Narayan & Popp (2010). For gradual transitions of unknown shape, `test_fourier_adf` (Enders & Lee 2012) and `test_fourier_kpss` (Becker, Enders & Lee 2006) add a low-frequency trigonometric pair:

```math
\Delta y_t = d_t'\beta + \alpha_1 \sin\!\left(\frac{2\pi k t}{T}\right) + \alpha_2 \cos\!\left(\frac{2\pi k t}{T}\right) + \gamma y_{t-1} + \sum_{j=1}^{p} \delta_j \Delta y_{t-j} + \varepsilon_t
```

where:
- ``k \in \{1, \dots, f_{\max}\}`` is the integer Fourier frequency chosen to minimize regression SSR
- ``\alpha_1, \alpha_2`` are the trigonometric loadings tested jointly via the auxiliary ``F``-statistic `f_statistic`
- ``\gamma`` is tested against frequency-dependent critical values when the Fourier ``F``-test confirms nonlinearity

For seasonal time series with periodicity ``s \in \{4, 12\}``, `test_hegy` [hegy1990](@cite), [beaulieu_miron1993](@cite) decomposes ``(1 - L^s)`` into the zero frequency (``\pi_1``), the Nyquist frequency ``\pi`` (``\pi_2``), and complex-conjugate seasonal harmonic pairs tested by joint ``F``-statistics.

```@example unit_root
r_za   = test_za(y_brk; trend=:constant, lags=0)
r_lm   = test_lm_unitroot(y_brk; breaks=1, trend=:level, lags=0)
r_2b   = test_adf_2break(y_2brk; trend=:level, lags=0)
r_fadf = test_fourier_adf(y_smooth; trend=:constant, fmax=3, lags=0)
r_fkps = test_fourier_kpss(y_smooth; trend=:constant, fmax=3)
r_hegy = test_hegy(y_seas; frequency=4, trend=:const_trend_seas, lags=0)
report(r_za)
```

```@example unit_root
(lm_break = r_lm.break_dates, lm_p = round(r_lm.pvalue; digits=4),
 adf2_breaks = (r_2b.break1, r_2b.break2), adf2_p = round(r_2b.pvalue; digits=4),
 fourier_k = r_fadf.frequency, fourier_F = round(r_fadf.f_statistic; digits=2),
 fkpss_p = round(r_fkps.pvalue; digits=4),
 hegy_t0 = round(r_hegy.t_zero; digits=2), hegy_Fseas = round(r_hegy.F_seasonal; digits=2))
```

Both `test_za` and `test_lm_unitroot` locate the level shift near observation 50 and reject the unit root; `test_adf_2break` detects both breaks in `y_2brk`; `test_fourier_adf` recovers ``k = 1`` with a large Fourier ``F``-statistic while `test_fourier_kpss` preserves stationarity; and `test_hegy` rejects unit roots at both the zero and seasonal frequencies on the deterministic-seasonal series `y_seas`.

### Long-Memory, Variance-Ratio & Explosive Bubble Tests

Semiparametric fractional-integration estimators test ``H_0\colon d = 0`` using only the lowest ``m`` Fourier frequencies ``\lambda_j = 2\pi j / T``. `test_gph` [geweke_porter_hudak1983](@cite) regresses ``\log I(\lambda_j)`` on ``-\log(4\sin^2(\lambda_j/2))``, whereas `test_local_whittle` [robinson1995](@cite) minimizes the concentrated Whittle objective ``R(d)``. For martingale-difference / random-walk increments ``x_t = \Delta y_t``, `test_variance_ratio` computes overlapping Lo–MacKinlay ratios [lo_mackinlay1988](@cite) and Chow–Denning joint maxima [chow_denning1993](@cite), with optional Wright rank/sign statistics [wright2000](@cite) and Kim wild-bootstrap p-values [kim2006](@cite):

```math
R(d) = \log\!\left(\frac{1}{m}\sum_{j=1}^{m} \lambda_j^{2d} I(\lambda_j)\right) - \frac{2d}{m}\sum_{j=1}^{m}\log\lambda_j, \qquad \text{VR}(q) = \frac{\hat{\sigma}_q^2}{\hat{\sigma}_1^2}
```

where:
- ``I(\lambda_j)`` is the sample periodogram at Fourier frequency ``\lambda_j = 2\pi j/T`` over ``j = 1, \dots, m`` (default ``m = \lfloor\sqrt{T}\rfloor``)
- ``d \in (-0.5, 1)`` is the fractional differencing order (`test_local_whittle` asymptotic SE is ``1/(2\sqrt{m})``)
- ``\text{VR}(q)`` is the ratio of the unbiased ``q``-period overlapping return variance ``\hat{\sigma}_q^2`` to the 1-period return variance ``\hat{\sigma}_1^2`` (equals ``1`` under a random walk)

To test the unit-root null against **mildly explosive** right-tailed alternatives, `test_sadf` [psy2011](@cite) and `test_gsadf` [psy2015](@cite) maximize recursive ADF statistics over expanding and rolling subsamples and date-stamp bubble episodes via the backward sup-ADF sequence:

```math
\text{GSADF}(r_0) = \sup_{r_2 \in [r_0, 1]} \text{BSADF}_{r_2}(r_0), \qquad \text{BSADF}_{r_2}(r_0) = \sup_{r_1 \in [0, r_2 - r_0]} \text{ADF}_{r_1}^{r_2}
```

where:
- ``r_0`` is the minimum window fraction (`:auto` uses ``0.01 + 1.8/\sqrt{T}``)
- ``\text{ADF}_{r_1}^{r_2}`` is the intercept-only ADF ``t``-statistic on subsample ``[\lfloor r_1 T\rfloor, \lfloor r_2 T\rfloor]``
- ``\text{BSADF}_{r_2}(r_0)`` is compared period by period against its simulated 95% null critical-value path `cv_seq` (`cv=:asymptotic` or `:wildboot` [phillips_shi2020](@cite)) to stamp `episodes`

```@example unit_root
r_gph = test_gph(diff(y_rw))
r_lw  = test_local_whittle(diff(y_rw))
r_vr  = test_variance_ratio(y_rw; q=[2, 4, 8], method=:wright, n_boot=20, rng=rng)
r_gs  = test_gsadf(y_bub; lags=0, n_sim=20, rng=rng)
report(r_gs)
```

```@example unit_root
(gph_d = round(r_gph.d; digits=3), lw_d = round(r_lw.d; digits=3),
 vr_q = round.(r_vr.vr; digits=3), vr_cd_p = round(r_vr.cd_star_pvalue; digits=4),
 bubble_episodes = r_gs.episodes)
```

```julia
plot_result(r_gs)
```

![BSADF bubble monitoring sequence](assets/plots/bubble_monitor.svg)
![BSADF bubble monitoring sequence (dark)](assets/plots/bubble_monitor_dark.svg)

`test_gph` and `test_local_whittle` place ``\hat{d}`` near zero on the differenced white-noise increments `diff(y_rw)`, `test_variance_ratio` returns variance ratios close to unity on the random walk `y_rw`, and `test_gsadf` rejects the unit root on `y_bub` in favor of an explosive episode matching the simulated bubble window.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `trend` | `Symbol` | `:constant` (`:both` ZA, `:level` LM/2-break, `:const_trend_seas` HEGY) | Deterministic specification: `:none`, `:constant`, `:trend` (or break/seasonal tokens per test). |
| `lags` | `Union{Int,Symbol}` | `:aic` (`:auto` HEGY, `0` SADF/GSADF) | Augmenting lag order, or `:aic` / `:bic` / `:hqic` / `:auto` selection. |
| `max_lags` | `Union{Int,Nothing}` | `nothing` | Upper bound for IC lag selection (defaults to ``\lfloor 12(T/100)^{1/4}\rfloor``). |
| `bandwidth` | `Union{Int,Symbol,Nothing}` | `:auto` (`nothing` Fourier KPSS) | Bartlett/Newey–West truncation bandwidth for `test_pp`, `test_kpss`, and `test_fourier_kpss`. |
| `trim` | `Real` | `0.15` (`0.10` `test_adf_2break`, `0` `test_gph`) | Endpoint trimming fraction for break searches, or lowest Fourier frequencies trimmed in `test_gph`. |
| `outlier` | `Symbol` | `:io` | Zivot–Andrews break dynamics: `:io` (innovational outlier) or `:ao` (additive outlier). |
| `breaks` | `Int` | `0` | Number of structural breaks (`0`, `1`, or `2`) in `test_lm_unitroot`. |
| `fmax` | `Int` | `3` | Maximum integer Fourier frequency (`1..5` for `test_fourier_adf`, capped at `3` for `test_fourier_kpss`). |
| `frequency` | `Int` | `4` | Seasonal periodicity for `test_hegy`: `4` (quarterly) or `12` (monthly). |
| `m` | `Union{Symbol,Int}` | `:default` | Low-frequency periodogram bandwidth for `test_gph` and `test_local_whittle` (``\lfloor\sqrt{T}\rfloor``). |
| `max_iter` | `Int` | `1000` | Maximum 1-D optimization iterations in `test_local_whittle`. |
| `q` | `AbstractVector{Int}` | `[2, 4, 8, 16]` | Aggregation horizons tested in `test_variance_ratio`. |
| `method` | `Symbol` | `:lomackinlay` | Variance-ratio estimator: `:lomackinlay` or `:wright` (adds rank `R1`/`R2` and sign `S1`). |
| `robust` | `Bool` | `true` | Report heteroskedasticity-robust ``Z^*(q)`` / Chow–Denning as primary in `test_variance_ratio`. |
| `n_boot` | `Int` | `0` | Kim (2006) wild-bootstrap replications in `test_variance_ratio` (`0` skips bootstrap). |
| `boot_weights` | `Symbol` | `:rademacher` | Wild-bootstrap multiplier distribution: `:rademacher` or `:normal`. |
| `r0` | `Union{Symbol,Real}` | `:auto` | Minimum window fraction for `test_sadf` and `test_gsadf` (`:auto` uses ``0.01 + 1.8/\sqrt{T}``). |
| `n_sim` | `Int` | `999` | Null Monte Carlo replications for `test_sadf` and `test_gsadf` critical values and p-values. |
| `cv` | `Symbol` | `:asymptotic` | Null simulation mode for `test_sadf`/`test_gsadf`: `:asymptotic` or `:wildboot`. |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional deterministic integer seed overriding `rng` in bootstrap/MC tests. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit RNG passed to `test_variance_ratio`, `test_sadf`, and `test_gsadf`. |
| `dates` | `Union{Nothing,Vector{String}}` | `nothing` | Optional date labels stored on `ZAResult`, `ADF2BreakResult`, and `BubbleResult`. |

## Stored Results

| Result Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `ADFResult{T}` | `statistic`, `pvalue`, `lags`, `regression`, `critical_values`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `PPResult{T}` / `KPSSResult{T}` | `statistic`, `pvalue`, `regression`, `critical_values`, `bandwidth`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `DFGLSResult{T}` | `statistic`, `pvalue`, `pt_statistic`, `pt_pvalue`, `MZa`, `MZt`, `MSB`, `MPT`, `lags`, `regression`, `critical_values`, `pt_critical_values`, `mgls_critical_values`, `nobs` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `ERSResult{T}` / `NgPerronResult{T}` | `P_T`, `pvalue` (`ERS`); `MZa`, `MZt`, `MSB`, `MPT` (`NgPerron`); `regression`, `critical_values`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `ZAResult{T}` / `ADF2BreakResult{T}` | `statistic`, `pvalue`, `break_index`/`break_fraction` (or `break1`/`break2`), `lags`, `critical_values`, `nobs`, `dates` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `LMUnitRootResult{T}` | `statistic`, `pvalue`, `breaks`, `break_dates`, `break_fractions`, `lags`, `regression`, `critical_values`, `nobs` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `FourierADFResult{T}` / `FourierKPSSResult{T}` | `statistic`, `pvalue`, `frequency`, `f_statistic`, `f_pvalue`, `regression`, `critical_values`, `f_critical_values`, `nobs` | `report`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `HEGYResult{T}` | `frequency`, `deterministic`, `lags`, `pi_coefs`, `t_zero`, `t_nyquist`, `pair_freqs`, `pair_F`, `F_seasonal`, `F_all`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `GPHResult{T}` / `LocalWhittleResult{T}` | `d`, `se`, `tstat`, `pval`, `m`, `n`, `trim` (`GPH`) / `objective` (`LocalWhittle`) | `show`, `pvalue`, `nobs`, `refs`, `Tables.columntable` |
| `VarianceRatioResult{T}` | `q`, `vr`, `z`, `z_star`, `cd_stat`, `cd_star_stat`, `cd_star_pvalue`, `R1`, `R2`, `S1`, `z_star_boot_pvalue`, `cd_boot_pvalue`, `nobs` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `BubbleResult{T}` | `kind`, `statistic`, `pvalue`, `critical_values`, `bsadf`, `cv_seq`, `r2_index`, `episodes`, `r0`, `adflag`, `cv_method`, `mc_reps`, `nobs`, `dates` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `VARStationarityResult{T,E}` | `is_stationary::Bool`, `eigenvalues`, `max_modulus`, `companion_matrix` | `report`, `plot_result`, `is_stationary(model)` |

## Methods & Formulas

- **Numerically stable OLS & scale invariance**: `test_adf` and `test_pp` solve least-squares regressions via QR factorization rather than normal equations so rescaling large trending levels never squares the condition number. `test_pp` uses the scale-invariant Phillips–Perron ``Z_t`` adjustment with effective residualized sum of squares ``\tilde{S} = [(X'X)^{-1}]_{\rho\rho}^{-1}``.
- **Null-calibrated critical values**: `test_adf` and `test_pp` use lag-adjusted MacKinnon response surfaces [mackinnon2010](@cite). `test_lm_unitroot` and `test_adf_2break` use ``1/T``-interpolated critical values simulated from the exact implemented search design (`trim=0.15` and `0.10`, respectively). `test_sadf` and `test_gsadf` generate right-tailed critical values and per-``r_2`` date-stamping sequences via `n_sim` random-walk or wild-bootstrap draws.
- **Diagnostics & typed errors**: Constant or non-finite inputs, invalid `trend`/`frequency`/`breaks`/`fmax` tokens, or insufficient observations (`n < 20` for ADF/PP/Ng–Perron, `n < 30` for DF-GLS/ERS, `n < 50` for ZA/LM/2-break/Fourier) raise `ArgumentError`. Rank-deficient or collinear designs across all candidate lag/break specifications raise `SingularSystemError <: MacroModelError`.

## References

- [beaulieu_miron1993](@cite)
- [chow_denning1993](@cite)
- [dickey_fuller1979](@cite)
- [ers1996](@cite)
- [geweke_porter_hudak1983](@cite)
- [hamilton1994](@cite)
- [hegy1990](@cite)
- [kim2006](@cite)
- [kpss1992](@cite)
- [lo_mackinlay1988](@cite)
- [mackinnon2010](@cite)
- [newey_west1987](@cite)
- [ng_perron2001](@cite)
- [phillips_perron1988](@cite)
- [phillips_shi2020](@cite)
- [psy2011](@cite)
- [psy2015](@cite)
- [robinson1995](@cite)
- [wright2000](@cite)
- [zivot_andrews1992](@cite)

**See also:** [Cointegration Tests](@ref cointegration_tests), [Structural Break & Stability Tests](@ref structural_breaks), [Panel Unit Root, Cointegration & Dependence Tests](@ref panel_tests), [ARIMA & State-Space Models](@ref arima_statespace), [Spectral Analysis](@ref spectral), [API Reference](@ref api_page).

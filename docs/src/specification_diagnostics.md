# [Residual, Normality & Specification Diagnostics](@id specification_diagnostics)

Post-estimation specification testing verifies whether residuals satisfy white-noise, homoskedasticity, normality, functional-form, and independence assumptions, compares nested models, and tests Granger causality and group equality. This page documents serial-correlation diagnostics (`test_ljung_box`, `test_box_pierce`, `test_durbin_watson`, `test_breusch_godfrey`), heteroskedasticity and ARCH-asymmetry tests (`test_white`, `test_breusch_pagan`, `test_glejser`, `test_harvey`, `test_arch_lm`, `test_ljung_box_squared`, `test_sign_bias`), multivariate normality and empirical-distribution goodness-of-fit tests (`test_jarque_bera`, `test_mardia`, `test_doornik_hansen`, `test_henze_zirkler`, `normality_summary`, `test_edf`), functional form, nonlinearity, collinearity, and influence diagnostics (`test_reset`, `test_bds`, `vif`, `influence_stats`), and nested-model, causality, equality, and correlation tests (`test_lr`, `test_lm`, `test_granger`, `test_granger_all`, `test_equality`, `test_t`, `test_anova`, `test_cor`).

```@setup spec_diag
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202605)

# Linear regression with multiplicative heteroskedasticity and regressor correlation
T = 120
x1 = randn(rng, T)
x2 = 0.6 .* x1 .+ sqrt(1 - 0.6^2) .* randn(rng, T)
X  = hcat(ones(T), x1, x2)
u  = exp.(0.45 .* x1) .* 0.5 .* randn(rng, T)
y  = 1.0 .+ 2.0 .* x1 .- 1.2 .* x2 .+ u
m_ols = estimate_reg(y, X; varnames=["const", "x1", "x2"])
e_ols = residuals(m_ols)

# Three-variable VAR(2) with directional Granger causality (var 1 -> var 2)
T_v = 100
Y_var = zeros(T_v, 3)
for t in 3:T_v
    Y_var[t, 1] = 0.5 * Y_var[t - 1, 1] + randn(rng)
    Y_var[t, 2] = 0.3 * Y_var[t - 1, 2] + 0.6 * Y_var[t - 1, 1] - 0.25 * Y_var[t - 2, 1] + randn(rng)
    Y_var[t, 3] = 0.4 * Y_var[t - 1, 3] + randn(rng)
end
m_var1 = estimate_var(Y_var, 1)
m_var2 = estimate_var(Y_var, 2)

# Grouped sample and paired vectors for equality & rank-correlation tests
grp   = vcat(fill("A", 20), fill("B", 20), fill("C", 20))
y_grp = vcat(randn(rng, 20), 0.9 .+ randn(rng, 20), -0.4 .+ randn(rng, 20))
x_cor = randn(rng, 60)
y_cor = 0.6 .* x_cor .+ 0.8 .* randn(rng, 60)
```

## Syntax

```julia
# Serial correlation & residual portmanteau tests
r_lb = test_ljung_box(y; lags=0, fitdf=0)
r_bp = test_box_pierce(y; lags=0, fitdf=0)
r_dw = test_durbin_watson(resid)
r_bg = test_breusch_godfrey(m::RegModel; lags=1)               # also (resid, X; lags=1)

# Heteroskedasticity, ARCH & volatility sign-bias diagnostics
r_w  = test_white(m::RegModel; cross_terms=true)               # also (resid, X; cross_terms=true)
r_he = test_breusch_pagan(m::RegModel; studentized=true, het_regressors=nothing)
r_gl = test_glejser(m::RegModel)                               # also (resid, X)
r_hv = test_harvey(m::RegModel)                                # also (resid, X)
r_al = test_arch_lm(y_or_model, q=5)                           # NamedTuple (statistic, pvalue, q)
r_q2 = test_ljung_box_squared(z_or_model; lags=10)             # NamedTuple (statistic, pvalue, lags)
r_sb = test_sign_bias(z_or_model)

# Multivariate normality & univariate EDF goodness-of-fit
r_jb = test_jarque_bera(model_or_U; method=:multivariate)      # or :component
r_md = test_mardia(model_or_U; type=:both)                     # :skewness, :kurtosis, :both
r_dh = test_doornik_hansen(model_or_U)
r_hz = test_henze_zirkler(model_or_U)
nsum = normality_summary(model_or_U)
r_ed = test_edf(y; dist=:normal, test=:ad, params=:estimate, theta=nothing)

# Functional form, nonlinearity, multicollinearity & influence
r_rs = test_reset(m::RegModel; powers=2:4)
r_bd = test_bds(y_or_model; m=2:6, eps_frac=0.7, n_boot=0, seed=nothing, rng=Random.default_rng())
v    = vif(m::RegModel)
inf  = influence_stats(m::RegModel)

# Nested model comparison, Granger causality, equality & rank correlation
r_lr = test_lr(m1, m2)
r_lm = test_lm(m1, m2)
r_gr = test_granger(model::VARModel, cause, effect)            # also VECMModel; test_granger_all(model)
r_eq = test_equality(y, g; test=:kruskal_wallis, equal_var=true, mu=0.0, alpha=0.05)
r_tt = test_t(x; mu=0.0)                                       # or test_t(x, y; paired=false, equal_var=true)
r_an = test_anova(y, g; equal_var=true)
r_cr = test_cor(x, y; method=:pearson, alpha=0.05, conf_level=nothing)
```

## Quick Start

Diagnose heteroskedasticity, serial correlation, functional form, and multicollinearity on the fitted OLS model `m_ols`:

```@example spec_diag
r_white = test_white(m_ols; cross_terms=true)
report(r_white)
```

```@example spec_diag
r_bp    = test_breusch_pagan(m_ols; studentized=true)
r_bg    = test_breusch_godfrey(m_ols; lags=2)
r_reset = test_reset(m_ols; powers=2:3)
(bp_p = round(r_bp.pvalue; digits=4),
 bg_p = round(r_bg.pvalue; digits=4),
 reset_p = round(r_reset.pvalue; digits=4),
 vifs = round.(vif(m_ols); digits=3))
```

Run the full multivariate normality battery on the VAR(2) residuals `m_var2`:

```@example spec_diag
report(normality_summary(m_var2))
```

## Specification & Usage

### Serial Correlation, Heteroskedasticity & ARCH Diagnostics

For residual autocorrelation, `test_ljung_box` (Ljung & Box 1978) and `test_box_pierce` (Box & Pierce 1970) sum squared sample autocorrelations up to lag ``h``, `test_durbin_watson` (Durbin & Watson 1950) checks lag-1 autocorrelation, and `test_breusch_godfrey` [breusch1978](@cite), [godfrey1978](@cite) regresses OLS residuals on ``X`` plus ``p`` zero-padded lagged residuals (remaining valid with lagged dependent variables). For conditional and unconditional variance misspecification, `test_white` [white1980](@cite), `test_breusch_pagan` [breusch_pagan1979](@cite), [koenker1981](@cite), `test_glejser` [glejser1969](@cite), `test_harvey` [harvey1976](@cite), `test_arch_lm` [engle1982](@cite), `test_ljung_box_squared`, and `test_sign_bias` [engle_ng1993](@cite) cover regressor-driven heteroskedasticity, volatility clustering, and leverage asymmetry:

```math
Q_{\text{LB}} = n(n+2)\sum_{k=1}^{h}\frac{\hat{\rho}_k^2}{n - k} \sim \chi^2(h - \text{fitdf}), \qquad \text{LM}_{\text{BG}} = n R^2_{\text{aux}} \sim \chi^2(p), \qquad \text{ARCH-LM} = (n - q) R^2_{\varepsilon^2} \sim \chi^2(q)
```

where:
- ``\hat{\rho}_k`` is the sample residual autocorrelation at lag ``k`` and `fitdf` adjusts degrees of freedom for estimated ARMA parameters
- ``R^2_{\text{aux}}`` is the centered ``R^2`` from regressing ``\hat{e}_t`` on ``(X_t, \hat{e}_{t-1}, \dots, \hat{e}_{t-p})`` in `test_breusch_godfrey` (which also reports the exact finite-sample ``F``-form in `f_stat`)
- ``R^2_{\varepsilon^2}`` is the ``R^2`` from regressing squared demeaned residuals ``\varepsilon_t^2`` on ``q`` lags ``\varepsilon_{t-1}^2, \dots, \varepsilon_{t-q}^2``

```@example spec_diag
r_lb = test_ljung_box(e_ols; lags=8)
r_dw = test_durbin_watson(e_ols)
r_gl = test_glejser(m_ols)
r_hv = test_harvey(m_ols)
r_al = test_arch_lm(e_ols, 4)
r_q2 = test_ljung_box_squared(e_ols; lags=6)
r_sb = test_sign_bias(e_ols ./ std(e_ols))
(lb_p = round(r_lb.pvalue; digits=4), dw = round(r_dw.statistic; digits=3),
 glejser_p = round(r_gl.pvalue; digits=4), harvey_p = round(r_hv.pvalue; digits=4),
 arch_lm_p = round(r_al.pvalue; digits=4), lb2_p = round(r_q2.pvalue; digits=4),
 sign_bias_p = round(r_sb.joint_pvalue; digits=4))
```

White, Breusch–Pagan, Glejser, and Harvey all detect the ``\exp(0.45 x_1)`` multiplicative heteroskedasticity in `m_ols` (`pvalue < 0.01`), while Ljung–Box, Durbin–Watson, Breusch–Godfrey, ARCH-LM, and Engle–Ng sign-bias confirm the absence of serial dependence and time-series volatility clustering.

### Normality, EDF Goodness-of-Fit & Nonlinearity (`test_bds`)

Multivariate Gaussianity of ``T \times k`` residual matrices or `VARModel` fits is tested via `test_jarque_bera` [jarque_bera1980](@cite), [lutkepohl2005](@cite), `test_mardia` [mardia1970](@cite), `test_doornik_hansen` [doornik_hansen2008](@cite), and `test_henze_zirkler` [henze_zirkler1990](@cite). For univariate distributional fit against seven continuous families (`:normal`, `:exponential`, `:logistic`, `:gumbel`, `:gamma`, `:weibull`, `:chisq`), `test_edf` computes Anderson–Darling [anderson_darling1954](@cite), Kolmogorov–Smirnov [marsaglia_tsang_wang2003](@cite), Lilliefors [lilliefors1967](@cite), [dallal_wilkinson1986](@cite), Cramér–von Mises, and Watson statistics [stephens1974](@cite). To detect residual nonlinearity or neglected dynamic structure after linear or GARCH filtering, `test_bds` [bds1996](@cite), [brock_hsieh_lebaron1991](@cite) evaluates correlation integrals ``C_m(\varepsilon)`` across embedding dimensions ``m``:

```math
\text{DH} = \sum_{j=1}^{k} (z_{1j}^2 + z_{2j}^2) \sim \chi^2(2k), \qquad w_m(\varepsilon) = \frac{\sqrt{T}\big(C_m(\varepsilon) - C_1(\varepsilon)^m\big)}{\hat{\sigma}_m(\varepsilon)} \xrightarrow{d} \mathcal{N}(0, 1)
```

where:
- ``z_{1j}, z_{2j}`` are the Bowman–Shenton transformed skewness and kurtosis statistics of the ``j``-th orthogonalized residual component in `test_doornik_hansen`
- ``C_m(\varepsilon)`` is the fraction of ``m``-history pairs within ``\ell_\infty`` distance ``\varepsilon = \text{eps\_frac}\cdot \hat{\sigma}`` and ``\hat{\sigma}_m(\varepsilon)`` is its asymptotic standard deviation under i.i.d. independence

```@example spec_diag
r_edf = test_edf(e_ols; dist=:normal, test=:ad, params=:estimate)
r_bds = test_bds(e_ols; m=2:4, eps_frac=0.7, n_boot=20, rng=rng)
report(r_edf)
```

```@example spec_diag
(bds_stats = round.(vec(r_bds.statistic); digits=3),
 bds_boot_p = round.(vec(r_bds.boot_pvalue); digits=3),
 small_sample_flag = r_bds.small_sample)
```

On the heteroskedastic OLS residuals `e_ols`, `test_edf` flags the heavy-tailed mixture departure from Gaussianity, while `test_bds` with permutation bootstrap (`n_boot=20`) demonstrates why empirical bootstrap p-values (`bds_boot_p`) should be preferred over the asymptotic ``\mathcal{N}(0,1)`` approximation when `small_sample` is `true` (``T < 200``).

### Nested Model Comparison, Granger Causality, Influence & Equality Tests

For nested models implementing `StatsAPI.loglikelihood`, `dof`, and `nobs`, `test_lr` [wilks1938](@cite), [neyman_pearson1933](@cite) and `test_lm` [rao1948](@cite), [silvey1959](@cite) automatically identify the restricted and unrestricted models by parameter count. In VAR systems, `test_granger` [granger1969](@cite) tests pairwise or block lag exclusion via a Wald ``\chi^2`` test (`test_granger_all` computes the full ``n \times n`` matrix; VECM Granger tests are also dispatched on `VECMModel`). For regression diagnostics and general nonparametric inference, `vif` and `influence_stats` [belsley_kuh_welsch1980](@cite), [cook1977](@cite) detect collinearity and high-leverage observations, while `test_equality`, `test_t`, `test_anova`, and `test_cor` provide parametric and rank-based location, scale, and association tests [bartlett1937](@cite), [brown_forsythe1974](@cite), [mann_whitney1947](@cite), [wilcoxon1945](@cite), [kruskal_wallis1952](@cite), [vanderwaerden1952](@cite), [spearman1904](@cite), [kendall1938](@cite):

```math
\text{LR} = -2(\ell_R - \ell_U) \sim \chi^2(q), \qquad \text{LM} = s(\hat{\theta}_R)'\big(-H(\hat{\theta}_R)\big)^{-1} s(\hat{\theta}_R) \sim \chi^2(q), \qquad W_{\text{Granger}} = \hat{\theta}'\hat{V}_{\theta}^{-1}\hat{\theta} \sim \chi^2(p \cdot |C|)
```

where:
- ``q = \text{dof}_U - \text{dof}_R`` is the number of parameter restrictions separating the nested models
- ``s(\hat{\theta}_R)`` and ``H(\hat{\theta}_R)`` are the score vector and Hessian of the unrestricted log-likelihood evaluated at the restricted estimate
- ``\hat{\theta}`` stacks the ``p`` lag coefficients from cause set ``C`` in the effect equation of a ``\text{VAR}(p)``

```@example spec_diag
r_lr  = test_lr(m_var1, m_var2)
r_lm  = test_lm(m_var1, m_var2)
r_g12 = test_granger(m_var2, 1, 2)
r_g21 = test_granger(m_var2, 2, 1)
report(r_g12)
```

```@example spec_diag
r_kw  = test_equality(y_grp, grp; test=:kruskal_wallis)
r_bf  = test_equality(y_grp, grp; test=:brown_forsythe)
r_an  = test_anova(y_grp, grp; equal_var=false)
r_sp  = test_cor(x_cor, y_cor; method=:spearman)
r_kd  = test_cor(x_cor, y_cor; method=:kendall)
inf   = influence_stats(m_ols)
(lr_p = round(r_lr.pvalue; digits=4), lm_p = round(r_lm.pvalue; digits=4),
 g21_p = round(r_g21.pvalue; digits=4),
 kw_p = round(r_kw.pvalue; digits=4), bf_p = round(r_bf.pvalue; digits=4),
 anova_p = round(r_an.pvalue; digits=4),
 spearman_rho = round(r_sp.estimate; digits=3), kendall_tau = round(r_kd.estimate; digits=3),
 n_high_lev = length(inf.high_leverage), max_cooksd = round(maximum(inf.cooksd); digits=3))
```

`test_granger` cleanly separates the true causal direction (`1 -> 2`, ``p < 0.001``) from the reverse direction (`2 -> 1`, non-significant), `test_equality` and `test_anova` reject equal group locations while `test_equality(...; test=:brown_forsythe)` preserves equal variances, and `test_cor` confirms strong positive rank association.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `lags` | `Int` | `0` (Ljung–Box/Box–Pierce), `1` (Breusch–Godfrey), `10` (Ljung–Box²) | Lag order tested (`0` selects ``\min(n-1, \text{round}(10\log_{10} n))``). |
| `fitdf` | `Int` | `0` | Estimated ARMA parameter count subtracted from portmanteau degrees of freedom. |
| `cross_terms` | `Bool` | `true` | Include pairwise regressor cross-products in `test_white`. |
| `studentized` | `Bool` | `true` | Use Koenker's non-normality-robust ``nR^2`` form (`true`) vs Gaussian ``\tfrac{1}{2}\text{ESS}`` (`false`) in `test_breusch_pagan`. |
| `het_regressors` | `Union{Nothing,AbstractMatrix}` | `nothing` | Custom variance-driver matrix for `test_breusch_pagan` (defaults to non-intercept columns of `X`). |
| `powers` | `AbstractVector{Int}` | `2:4` | Powers of fitted values ``\hat{y}^p`` added in `test_reset`. |
| `method` | `Symbol` | `:multivariate` (`test_jarque_bera`), `:pearson` (`test_cor`) | `:multivariate`/`:component` for JB; `:pearson`, `:spearman`, or `:kendall` for `test_cor`. |
| `type` | `Symbol` | `:both` | Mardia variant in `test_mardia`: `:skewness`, `:kurtosis`, or `:both`. |
| `dist` | `Symbol` | `:normal` | Null distribution in `test_edf`: `:normal`, `:exponential`, `:logistic`, `:gumbel`, `:gamma`, `:weibull`, `:chisq`. |
| `test` | `Symbol` | `:ad` (`test_edf`), required (`test_equality`) | EDF statistic (`:ad`, `:ks`, `:lilliefors`, `:cvm`, `:watson`) or equality test (`:t`, `:anova`, `:mann_whitney`, `:wilcoxon`, `:kruskal_wallis`, `:van_der_waerden`, `:median`, `:f`, `:bartlett`, `:levene`, `:brown_forsythe`, `:siegel_tukey`). |
| `params` | `Symbol` | `:estimate` | Parameter handling in `test_edf`: `:estimate` (ML-fit) or `:specified` (pass `theta`). |
| `theta` | `Any` | `nothing` | Fixed null distribution parameters required when `params=:specified` in `test_edf`. |
| `m` | `AbstractVector{Int}` | `2:6` | Embedding dimensions evaluated in `test_bds`. |
| `eps_frac` | `Union{Real,AbstractVector}` | `0.7` | Distance threshold multiplier(s) ``\varepsilon = \text{eps\_frac}\cdot\hat{\sigma}`` in `test_bds`. |
| `n_boot` | `Int` | `0` | Permutation-bootstrap replications in `test_bds` (`0` uses asymptotic ``\mathcal{N}(0,1)`` only). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional deterministic seed for the `test_bds` permutation bootstrap. |
| `rng` | `Random.AbstractRNG` | `Random.default_rng()` | Explicit RNG for `test_bds`. |
| `equal_var` | `Bool` | `true` | Pooled equal-variance (`true`) vs Welch unequal-variance (`false`) in `test_equality`, `test_t`, and `test_anova`. |
| `paired` | `Bool` | `false` | Paired differences `t`-test (`true`) vs two-sample (`false`) in `test_t(x, y)`. |
| `mu` | `Real` | `0.0` | Null mean ``\mu_0`` in one-sample `test_t(x; mu=0.0)`. |
| `alpha` | `Real` | `0.05` | Significance level for `test_equality` and default Fisher-``z`` CI (`1 - alpha`) in `test_cor`. |
| `conf_level` | `Union{Nothing,Real}` | `nothing` | Explicit confidence level overriding `1 - alpha` in `test_cor`. |

## Stored Results

| Result Type | Key Fields | Accessors & Reporting |
|---|---|---|
| `LjungBoxResult{T}` / `BoxPierceResult{T}` / `DurbinWatsonResult{T}` | `statistic`, `pvalue`, `nobs`; plus `df`, `lags` (`LB`/`BP`) | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `RegDiagnosticResult{T}` | `test_name`, `h0`, `statistic`, `pvalue`, `df`, `f_stat`, `f_pvalue`, `f_df`, `aux_r2`, `n` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `SignBiasTestResult{T}` | `sign_bias`, `sign_bias_t`, `sign_bias_p`, `neg_size_t`, `neg_size_p`, `pos_size_t`, `pos_size_p`, `joint_statistic`, `joint_pvalue`, `dof` | `report`, `pvalue`, `dof`, `Tables.columntable` |
| `NormalityTestResult{T}` / `NormalityTestSuite{T}` | `test_name`, `statistic`, `pvalue`, `df`, `n_vars`, `n_obs`, `components`, `component_pvalues`; `results`, `residuals` (`Suite`) | `report`, `plot_result`, `pvalue`, `Tables.columntable` |
| `EDFTestResult{T}` | `test`, `dist`, `params`, `statistic`, `raw_statistic`, `pvalue`, `nobs`, `theta`, `critical_values`, `case` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `BDSResult{T}` | `m`, `eps`, `eps_frac`, `sd`, `statistic`, `pvalue`, `boot_pvalue`, `C`, `nobs`, `small_sample`, `bootstrap`, `seed` | `report`, `plot_result`, `pvalue` (min cell), `nobs`, `Tables.columntable` |
| `InfluenceStats{T}` | `hat`, `student_internal`, `student_external`, `dffits`, `cooksd`, `dfbetas`, `sigma`, `high_leverage`, `influential`, `varnames`, `n`, `k` | `report` |
| `LRTestResult{T}` / `LMTestResult{T}` | `statistic`, `pvalue`, `df`; plus `loglik_restricted`/`loglik_unrestricted`/`dof_*` (`LR`) or `score_norm` (`LM`) | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `GrangerCausalityResult{T}` | `statistic`, `pvalue`, `df`, `cause`, `effect`, `n`, `p`, `nobs`, `test_type` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `EqualityTestResult{T}` / `CorTestResult{T}` | `test_name`/`method`, `statistic`, `pvalue`, `df1`/`df2` (`Eq`) or `estimate`/`ci_lower`/`ci_upper` (`Cor`), `exact`, `detail` | `report`, `plot_result` (`Eq`), `pvalue`, `nobs`, `Tables.columntable` |

## Methods & Formulas

- **Collinearity-pruned auxiliary regressions**: `test_white`, `test_breusch_pagan`, `test_glejser`, `test_harvey`, `test_breusch_godfrey`, and `test_reset` drop linearly dependent auxiliary columns (for example, squared binary dummies in `test_white`) via column-pivoted QR before computing ``R^2`` and degrees of freedom. `test_arch_lm` normalizes ``\varepsilon_t^2`` by its mean for exact scale invariance.
- **EDF critical-value coverage & small-sample warnings**: Under `params=:estimate`, analytical/tabulated p-values exist for `dist=:normal` (Case 3, [stephens1974](@cite), [dallal_wilkinson1986](@cite)); other estimated-parameter families return `pvalue = NaN` and record the reason in `case`. `test_bds` warns automatically when ``T < 200`` so users switch to `n_boot > 0`.
- **Nested-model LM dispatch**: `test_lr` accepts any pair of models implementing `loglikelihood`, `dof`, and `nobs` (clamping negative LR with a warning if optimization converged poorly), while `test_lm` supports nested `AbstractARIMAModel`, `VARModel`, and `AbstractVolatilityModel` pairs (including `ARCHModel` nested inside `GARCHModel`).
- **Typed error guards**: Equal-`dof` pairs in `test_lr`/`test_lm`, `cause == effect` or out-of-bounds indices in `test_granger`, two-group-only equality tests called with ``k \ne 2`` groups, `test=:lilliefors` outside estimated normality, missing `theta` under `params=:specified`, zero-variance vectors in `test_edf`/`test_bds`, or `powers < 2` in `test_reset` throw `ArgumentError`.

## References

- [anderson_darling1954](@cite)
- [bartlett1937](@cite)
- [bds1996](@cite)
- [belsley_kuh_welsch1980](@cite)
- [breusch1978](@cite)
- [breusch_pagan1979](@cite)
- [brock_hsieh_lebaron1991](@cite)
- [brown_forsythe1974](@cite)
- [cook1977](@cite)
- [dallal_wilkinson1986](@cite)
- [doornik_hansen2008](@cite)
- [engle1982](@cite)
- [engle_ng1993](@cite)
- [glejser1969](@cite)
- [godfrey1978](@cite)
- [granger1969](@cite)
- [harvey1976](@cite)
- [henze_zirkler1990](@cite)
- [jarque_bera1980](@cite)
- [kendall1938](@cite)
- [koenker1981](@cite)
- [kruskal_wallis1952](@cite)
- [lilliefors1967](@cite)
- [lutkepohl2005](@cite)
- [mann_whitney1947](@cite)
- [mardia1970](@cite)
- [marsaglia_tsang_wang2003](@cite)
- [neyman_pearson1933](@cite)
- [ramsey1969](@cite)
- [rao1948](@cite)
- [silvey1959](@cite)
- [spearman1904](@cite)
- [stephens1974](@cite)
- [vanderwaerden1952](@cite)
- [white1980](@cite)
- [wilcoxon1945](@cite)
- [wilks1938](@cite)

**See also:** [Linear Regression, IV & Systems](@ref linear_iv_systems), [Structural Break & Stability Tests](@ref structural_breaks), [VAR & Bayesian VAR](@ref var_bvar), [Volatility & Stochastic Volatility](@ref volatility), [Spectral Analysis](@ref spectral), [Statistical Identification & Non-Gaussian SVAR](@ref statistical_identification), [API Reference](@ref api_page).

# [Distributional Goodness-of-Fit Tests](@id normality_tests)

Gaussian likelihood inference, bootstrap calibration, and non-Gaussian structural shock identification all depend on diagnosing departures from normality and comparing empirical distributions across samples. This page documents multivariate normality tests (`test_jarque_bera`, `test_mardia`, `test_doornik_hansen`, `test_henze_zirkler`, `normality_summary`), univariate empirical-distribution goodness-of-fit tests (`test_edf`), parametric and nonparametric group-equality tests (`test_equality`, `test_t`, `test_anova`), and rank-association tests (`test_cor`).

```@setup normality_tests
using MacroEconometricModels, Random, Statistics
rng = Xoshiro(202653)

# Benchmark 1: Three-variable U.S. quarterly VAR(2) residuals from FRED-QD
qd = load_example(:fred_qd)
gdp_raw = to_vector(qd, "GDPC1")
cpi_raw = to_vector(qd, "CPIAUCSL")
ffr_raw = to_vector(qd, "FEDFUNDS")
valid = .!isnan.(gdp_raw) .& .!isnan.(cpi_raw) .& .!isnan.(ffr_raw)
Y_var = hcat(400.0 .* diff(log.(gdp_raw[valid])),
             400.0 .* diff(log.(cpi_raw[valid])),
             diff(ffr_raw[valid]))
m_var = estimate_var(Y_var, 2)
e_gdp = residuals(m_var)[:, 1]

# Benchmark 2: Mroz (1987) cross-sectional labor-supply dataset (N = 753)
cs_col(d::CrossSectionData, name::AbstractString) =
    d.data[:, findfirst(==(name), d.varnames)]
mroz = load_example(:mroz)
inlf = cs_col(mroz, "inlf")
educ = cs_col(mroz, "educ")
faminc = cs_col(mroz, "faminc")
grp_inlf = [v == 1.0 ? "Working" : "NotWorking" for v in inlf]
educ_tier = [e < 12 ? "NoHS" : (e == 12 ? "HS" : "College") for e in educ]

mroz_w = dropna(mroz; vars=["lwage", "educ"])
lwage_w = cs_col(mroz_w, "lwage")
educ_w  = cs_col(mroz_w, "educ")
```

## Syntax

```julia
# Multivariate normality tests (VARModel or T x k residual matrix U)
r_jb = test_jarque_bera(model_or_U; method=:multivariate)
r_md = test_mardia(model_or_U; type=:both)
r_dh = test_doornik_hansen(model_or_U)
r_hz = test_henze_zirkler(model_or_U)
nsum = normality_summary(model_or_U)

# Univariate empirical-distribution goodness-of-fit battery
r_ed = test_edf(y; dist=:normal, test=:ad, params=:estimate, theta=nothing)

# Parametric and nonparametric equality and rank-correlation tests
r_eq = test_equality(y, g; test=:kruskal_wallis, equal_var=true, mu=0.0, alpha=0.05)
r_tt = test_t(x; mu=0.0)                                       # or test_t(x, y; paired=false, equal_var=true)
r_an = test_anova(y, g; equal_var=true)
r_cr = test_cor(x, y; method=:pearson, alpha=0.05, conf_level=nothing)
```

## Quick Start

Run the complete four-test multivariate normality battery on the FRED-QD quarterly VAR(2) residuals with `normality_summary`:

```@example normality_tests
report(normality_summary(m_var))
```

Test univariate normality of the GDP-growth equation residuals with the Anderson–Darling EDF statistic (`test_edf`):

```@example normality_tests
report(test_edf(e_gdp; dist=:normal, test=:ad, params=:estimate))
```

Compare family income across female labor-force participation groups in the Mroz (1987) dataset [mroz1987](@cite) using the nonparametric Kruskal–Wallis test (`test_equality`):

```@example normality_tests
report(test_equality(faminc, grp_inlf; test=:kruskal_wallis))
```

## Model Specification

For ``T \times k`` standardized residuals ``\hat{u}_t`` with sample covariance ``\hat{\Sigma}``, multivariate normality tests probe third and fourth moments or characteristic-function distance. `test_jarque_bera` [jarque_bera1980](@cite), [lutkepohl2005](@cite) orthogonalizes residuals via Cholesky factor ``P`` (``\hat{\Sigma} = PP'``) and sums squared skewness and excess-kurtosis terms; `test_mardia` [mardia1970](@cite) computes invariant Mahalanobis skewness ``b_{1,k}`` and kurtosis ``b_{2,k}``; `test_doornik_hansen` [doornik_hansen2008](@cite) applies Bowman–Shenton omnibus transformations ``(z_{1j}, z_{2j})`` to correlation-eigenvalue-orthogonalized residuals; and `test_henze_zirkler` [henze_zirkler1990](@cite) measures weighted ``L^2`` distance between the empirical and Gaussian characteristic functions:

```math
\text{DH} = \sum_{j=1}^{k}\big(z_{1j}^2 + z_{2j}^2\big) \sim \chi^2(2k), \qquad A^2 = -n - \frac{1}{n}\sum_{i=1}^{n}(2i - 1)\Big[\ln F(y_{(i)}; \hat{\theta}) + \ln\!\big(1 - F(y_{(n+1-i)}; \hat{\theta})\big)\Big]
```

where:
- ``z_{1j}, z_{2j}`` are the transformed skewness and kurtosis normal scores for orthogonalized component ``j = 1, \dots, k`` in `test_doornik_hansen`
- ``y_{(1)} \le \dots \le y_{(n)}`` are sorted observations and ``F(\cdot; \hat{\theta})`` is the candidate CDF in the Anderson–Darling statistic ``A^2`` [anderson_darling1954](@cite)
- `test_edf` also evaluates Kolmogorov–Smirnov [marsaglia_tsang_wang2003](@cite), Lilliefors [lilliefors1967](@cite), [dallal_wilkinson1986](@cite), Cramér–von Mises ``W^2``, and Watson ``U^2`` [stephens1974](@cite)

For cross-group comparisons and monotonic association, `test_equality`, `test_t`, `test_anova`, and `test_cor` provide exact and asymptotic location, dispersion, and rank-correlation statistics [bartlett1937](@cite), [brown_forsythe1974](@cite), [kruskal_wallis1952](@cite), [mann_whitney1947](@cite), [wilcoxon1945](@cite), [vanderwaerden1952](@cite), [spearman1904](@cite), [kendall1938](@cite):

```math
H = \frac{12}{N(N + 1)}\sum_{g=1}^{G} n_g \bar{R}_g^2 - 3(N + 1) \sim \chi^2(G - 1), \qquad \tau_b = \frac{C - D}{\sqrt{(n_0 - n_1)(n_0 - n_2)}}
```

where:
- ``\bar{R}_g`` is the mean rank in group ``g`` of size ``n_g`` (``N = \sum_g n_g``) in the tie-corrected Kruskal–Wallis statistic ``H``
- ``C`` and ``D`` count concordant and discordant observation pairs in Kendall's ``\tau_b`` with tie adjustments ``n_1, n_2`` and ``n_0 = n(n - 1)/2``

## Empirical Usage

### Individual Multivariate Normality Diagnostics

Significant non-Gaussianity in VAR residuals motivates either heteroskedasticity-robust inference or statistical SVAR identification via higher moments ([Non-Gaussian SVAR](@ref svar_nongaussian)). Running `test_doornik_hansen` and `test_henze_zirkler` individually on `m_var` provides component-level skewness/kurtosis breakdowns and lognormal characteristic-function p-values:

```@example normality_tests
report(test_doornik_hansen(m_var))
```

```@example normality_tests
report(test_henze_zirkler(m_var))
```

### Empirical Distribution Function Alternatives

Besides Anderson–Darling (`:ad`), which weights the tails most heavily, `test_edf` supports Lilliefors (`:lilliefors`) and Cramér–von Mises (`:cvm`) for estimated-parameter Gaussianity as well as exact null checks against fully specified parameters (`params=:specified`, `theta=(mu, sigma)`):

```@example normality_tests
report(test_edf(e_gdp; dist=:normal, test=:lilliefors, params=:estimate))
```

### Group Equality Testing

On the Mroz (1987) microeconomic sample, Welch's unequal-variance ANOVA (`test_anova(...; equal_var=false)`) and the Brown–Forsythe dispersion test (`test_equality(...; test=:brown_forsythe)`) compare family income distributions across education tiers:

```@example normality_tests
report(test_anova(faminc, educ_tier; equal_var=false))
```

```@example normality_tests
report(test_equality(faminc, educ_tier; test=:brown_forsythe))
```

### Rank Association Testing

To quantify monotonic wage returns to schooling without imposing linear Gaussianity, evaluate Spearman's ``\rho`` and Kendall's ``\tau_b`` via `test_cor`:

```@example normality_tests
report(test_cor(educ_w, lwage_w; method=:spearman))
```

```@example normality_tests
report(test_cor(educ_w, lwage_w; method=:kendall))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:multivariate` (`test_jarque_bera`), `:pearson` (`test_cor`) | `:multivariate` or `:component` for Jarque–Bera; `:pearson`, `:spearman`, or `:kendall` for `test_cor`. |
| `type` | `Symbol` | `:both` | Mardia statistic in `test_mardia`: `:skewness`, `:kurtosis`, or `:both`. |
| `dist` | `Symbol` | `:normal` | Null distribution family in `test_edf`: `:normal`, `:exponential`, `:logistic`, `:gumbel`, `:gamma`, `:weibull`, `:chisq`. |
| `test` | `Symbol` | `:ad` (`test_edf`), required (`test_equality`) | EDF statistic (`:ad`, `:ks`, `:lilliefors`, `:cvm`, `:watson`) or equality test (`:t`, `:anova`, `:mann_whitney`, `:wilcoxon`, `:kruskal_wallis`, `:van_der_waerden`, `:median`, `:f`, `:bartlett`, `:levene`, `:brown_forsythe`, `:siegel_tukey`). |
| `params` | `Symbol` | `:estimate` | Parameter mode in `test_edf`: `:estimate` (ML-fit) or `:specified` (pass `theta`). |
| `theta` | `Any` | `nothing` | Fixed null distribution parameters required when `params=:specified` in `test_edf`. |
| `equal_var` | `Bool` | `true` | Pooled equal-variance (`true`) versus Welch unequal-variance (`false`) in `test_equality`, `test_t`, and `test_anova`. |
| `paired` | `Bool` | `false` | Paired differences `t`-test (`true`) versus two-sample (`false`) in `test_t(x, y)`. |
| `mu` | `Real` | `0.0` | Null mean ``\mu_0`` in one-sample `test_t(x; mu=0.0)` and `test_equality`. |
| `alpha` | `Real` | `0.05` | Significance level in `test_equality` and default Fisher-``z`` confidence level (`1 - alpha`) in `test_cor`. |
| `conf_level` | `Union{Nothing,Real}` | `nothing` | Explicit confidence level overriding `1 - alpha` in `test_cor`. |

## Stored Results

| Result Type | Key Fields | Accessors |
|---|---|---|
| `NormalityTestResult{T}` | `test_name::Symbol`, `statistic::T`, `pvalue::T`, `df::Int`, `n_vars::Int`, `n_obs::Int`, `components::Vector{T}`, `component_pvalues::Vector{T}` | `report`, `plot_result`, `pvalue`, `Tables.columntable` |
| `NormalityTestSuite{T}` | `results::Vector{NormalityTestResult{T}}`, `residuals::Matrix{T}` | `report`, `plot_result`, `Tables.columntable` |
| `EDFTestResult{T}` | `test::Symbol`, `dist::Symbol`, `params::Symbol`, `statistic::T`, `raw_statistic::T`, `pvalue::T`, `nobs::Int`, `theta::Vector{T}`, `critical_values::Dict{Int,T}`, `case::String` | `report`, `pvalue`, `nobs`, `Tables.columntable` |
| `EqualityTestResult{T}` | `test_name::Symbol`, `statistic::T`, `pvalue::T`, `df1::T`, `df2::T`, `n_groups::Int`, `group_sizes::Vector{Int}`, `exact::Bool`, `detail::String` | `report`, `plot_result`, `pvalue`, `nobs`, `dof`, `Tables.columntable` |
| `CorTestResult{T}` | `method::Symbol`, `estimate::T`, `statistic::T`, `pvalue::T`, `n::Int`, `df::T`, `ci_lower::T`, `ci_upper::T`, `exact::Bool`, `detail::String`, `conf_level::T` | `report`, `pvalue`, `nobs`, `Tables.columntable` |

## Methodology

### Ordering Invariance in Multivariate Normality

Because the Cholesky-based Jarque–Bera test depends on variable ordering [lutkepohl2005](@cite), `normality_summary` pairs it with three affine-invariant tests (`test_mardia`, `test_doornik_hansen`, and `test_henze_zirkler`). In small samples (``T < 100``), `test_doornik_hansen` and `test_henze_zirkler` maintain closer nominal size than asymptotic skewness/kurtosis approximations [doornik_hansen2008](@cite).

### EDF Null Case Coverage

Under `params=:specified`, exact or high-precision asymptotic p-values are computed for every supported continuous family via the probability integral transform [stephens1974](@cite), [marsaglia_tsang_wang2003](@cite). Under `params=:estimate`, Stephens's Case 3 modified statistics and Dallal–Wilkinson Lilliefors p-values [dallal_wilkinson1986](@cite) apply to `dist=:normal`; estimated-parameter non-normal families return the exact EDF statistic with `pvalue = NaN` and record the null case in `case`.

### Error Diagnostics

- `ArgumentError`: raised for unsupported `method`, `type`, `dist`, `test`, or `params` tokens, missing `theta` when `params=:specified`, `test=:lilliefors` outside estimated normality, zero-variance vectors, two-group-only equality tests called with more than two groups, mismatched lengths in `test_cor` or `test_equality`, or non-finite values.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Functional Form Diagnostics](@ref functional_form_tests), [Heteroskedasticity Diagnostics](@ref heteroskedasticity_tests), [Non-Gaussian SVAR](@ref svar_nongaussian), [Reduced-Form Vector Autoregression](@ref var), [Hypothesis Testing API](@ref api_teststat).

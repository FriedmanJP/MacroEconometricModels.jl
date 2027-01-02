# [Least Squares Regression](@id ols_wls)

Estimates cross-sectional linear regression models by ordinary least squares (OLS) and weighted least squares (WLS) with classical, heteroskedasticity-consistent (`:hc0`–`:hc3`), one-way cluster-robust, and Conley spatial-HAC covariance matrices, paired with few-cluster wild cluster bootstrap inference, leverage and influence diagnostics, and automated variable selection.

## Syntax

```julia
# Cross-sectional OLS and WLS estimation (array or CrossSectionData)
m = estimate_reg(y, X; cov_type=:hc1, weights=nothing, varnames=nothing,
                 clusters=nothing, coords=nothing, cutoff=0.0,
                 conley_kernel=:bartlett, conley_metric=:euclidean,
                 time=nothing, time_cutoff=0, conley_psd=true,
                 collinearity=:omit, depvar="y")
m = estimate_reg(cs, depvar, indepvars; intercept=true, cov_type=:hc1,
                 weights=nothing, clusters=nothing, collinearity=:omit)

# Standalone Conley spatial-HAC covariance and wild cluster bootstrap
V_con = conley_se(m; coords, cutoff, kernel=:bartlett, metric=:euclidean,
                  time=nothing, time_cutoff=0, time_kernel=:bartlett, psd=true)
wcb   = wild_cluster_bootstrap(m, coefficient, null_value=0.0; clusters=nothing,
                               n_boot=999, weights=:rademacher, imposenull=true,
                               ci=true, conf_level=DEFAULT_CI_MICRO,
                               ci_gridpoints=25, enumerate=nothing,
                               seed=nothing, rng=Random.default_rng())

# Collinearity, influence, and automated subset selection
v_vif = vif(m)
inf   = influence_stats(m)
sel   = select_variables(y, X; method=:bidirectional, criterion=:pvalue,
                         p_enter=0.05, p_remove=0.10, p_gets=0.05,
                         diag_level=0.05, bg_lags=1, keep=nothing,
                         varnames=nothing)
```

## Quick Start

Fit a Mincer log-wage regression on the 428 working women in the Mroz [mroz1987](@cite) dataset with heteroskedasticity-consistent (`:hc1`) standard errors:

```@example ols_wls
using MacroEconometricModels, Random
rng = Xoshiro(20260501)
mroz = load_example(:mroz)
mroz_w = keeprows(mroz, mroz[:, "inlf"] .== 1.0)
m_ols = estimate_reg(mroz_w, :lwage, [:educ, :exper, :expersq, :city]; cov_type=:hc1)
report(m_ols)
```

Compare leverage-adjusted `:hc3` standard errors and annual-hours weighted least squares (WLS) on the same working-women sample:

```@example ols_wls
m_hc3 = estimate_reg(mroz_w, :lwage, [:educ, :exper, :expersq, :city]; cov_type=:hc3)
m_wls = estimate_reg(mroz_w, :lwage, [:educ, :exper, :expersq, :city];
                     cov_type=:hc1, weights=mroz_w[:, "hours"])
report(m_hc3)
report(m_wls)
```

## Model Specification

Given ``n`` cross-sectional observations ``\{(y_i, x_i)\}_{i=1}^{n}`` with positive analytic weights ``w_i > 0`` (`weights = nothing` sets ``W = I_n``), [`estimate_reg`](@ref) solves the linear regression model ``y = X\beta + u`` via weighted normal equations and sandwich covariance estimation [white1980](@cite), [cameron_gelbach_miller2011](@cite):

```math
\hat{\beta} = (X' W X)^{-1} X' W y, \qquad
\widehat{\operatorname{Var}}(\hat{\beta}) = (X' W X)^{-1} \hat{S} (X' W X)^{-1}
```

where:
- ``y \in \mathbb{R}^n`` is the outcome vector and ``X \in \mathbb{R}^{n \times k}`` is the regressor design matrix (passing a `CrossSectionData` container prepends an intercept column when `intercept = true`),
- ``W = \operatorname{diag}(w_1, \dots, w_n)`` is the positive diagonal WLS weight matrix (reducing to ``I_n`` for OLS),
- ``\hat{S} \in \mathbb{R}^{k \times k}`` is the middle covariance ("meat") matrix selected by `cov_type`: classical homoskedastic (`:ols`), White heteroskedasticity-consistent (`:hc0`–`:hc3`), one-way cluster-robust (`:cluster`), or Conley spatial-HAC (`:conley`).

Under ``\mathbb{E}[u_i \mid x_i] = 0`` and full column rank of ``X`` (or after order-preserving pivoted-QR omission of collinear columns under `collinearity = :omit`), ``\hat{\beta}`` is consistent and asymptotically normal. When observations are grouped into ``G`` independent clusters ``\mathcal{C}_1, \dots, \mathcal{C}_G``, the cluster-robust meat aggregates score vectors within clusters as ``\hat{S}_{\text{cl}} = c_{\text{df}} \sum_{g=1}^{G} (X_g' \hat{u}_g)(X_g' \hat{u}_g)'`` with small-sample degree-of-freedom scaling ``c_{\text{df}} = \frac{G}{G - 1}\frac{n - 1}{n - k}``.

## Empirical Usage

### Heteroskedastic Wage Regressions

On the working-women subsample of [mroz1987](@cite), education raises log hourly wages by roughly 10.6 percent per year, while experience exhibits the concave lifecycle profile captured by a positive linear term and negative quadratic term. Hours-weighted WLS weights each worker in proportion to annual labor supply, modestly shifting the return to schooling and city wage premium toward full-time earners.

Compute leverage and Cook's distance influence diagnostics [cook1977](@cite), [belsley_kuh_welsch1980](@cite) directly from the fitted `RegModel`:

```@example ols_wls
inf = influence_stats(m_ols)
fig_diag = plot_result(m_ols; view=:diagnostics)
fig_inf = plot_result(inf)
report(inf)
```

![OLS residual diagnostics and leverage summary](../assets/plots/reg_ols_diagnostics.svg)
![OLS residual diagnostics and leverage summary (dark)](../assets/plots/reg_ols_diagnostics_dark.svg)

![Cross-sectional coefficient forest plot with confidence intervals](../assets/plots/micro_coef_forest.svg)
![Cross-sectional coefficient forest plot with confidence intervals (dark)](../assets/plots/micro_coef_forest_dark.svg)

### State-Clustered Wild Bootstrap Inference

When observations are grouped within uneven state-level clusters, standard cluster-robust Wald tests can distort finite-sample size [cameron_gelbach_miller2008](@cite), [cameron_gelbach_miller2011](@cite). Using 238 US counties across 48 contiguous-state clusters (`state_fips`) from the merged Census, BEA, and BLS benchmark [census_cbp_bea_bls](@cite), regress log per-capita personal income on the county unemployment rate and land area with state-clustered covariance, then run the null-imposed wild cluster bootstrap (WCR, `imposenull = true`):

```@example ols_wls
cnty = load_example(:us_counties)
state_cl = Int.(cnty[:, "state_fips"])
m_cl = estimate_reg(cnty, :log_pc_income, [:unemp_rate, :land_area];
                    cov_type=:cluster, clusters=state_cl)
wcb = wild_cluster_bootstrap(m_cl, "unemp_rate", 0.0; clusters=state_cl,
                             n_boot=499, ci=true, ci_gridpoints=15, rng=rng)
report(m_cl)
report(wcb)
```

Because ``2^{48}`` exceeds `n_boot`, [`wild_cluster_bootstrap`](@ref) automatically draws `499` cluster-level Rademacher sign vectors (while switching to exact enumeration whenever ``2^G \le \texttt{n\_boot}``). Higher county unemployment is strongly associated with lower per-capita personal income, and the test-inverted bootstrap interval confirms the rejection of ``H_0: \beta_{\text{unemp\_rate}} = 0``.

### Spatial-HAC Standard Errors

When cross-sectional residuals correlate across neighboring geographic units within radius `cutoff`, pass `cov_type = :conley` together with coordinate matrix `coords` (`n × 2`) [conley1999](@cite). Using authentic US Census Gazetteer county internal-point centroid coordinates (`lat`, `lon` in decimal degrees) [census_cbp_bea_bls](@cite), estimate the same income equation with a 250 km great-circle `:haversine` Bartlett kernel:

```@example ols_wls
coords_c = hcat(cnty[:, "lat"], cnty[:, "lon"])
m_conley = estimate_reg(cnty, :log_pc_income, [:unemp_rate, :land_area];
                        cov_type=:conley, coords=coords_c, cutoff=250.0,
                        conley_kernel=:bartlett, conley_metric=:haversine,
                        conley_psd=true)
report(m_conley)
```

Unlike state-level clustering, which imposes zero covariance across state borders, the Haversine Conley estimator smoothly down-weights cross-county error covariance between neighboring counties within 250 km regardless of administrative boundaries.

### Automated Variable Selection

For exploratory specification search, [`select_variables`](@ref) implements forward, backward, bidirectional stepwise, exact best-subset, and multi-path General-to-Specific (GETS) reduction [hoover_perez1999](@cite), [hendry_krolzig2005](@cite), [pretis2018](@cite). Under `method = :gets`, candidate reductions are gated by diagnostic tests and compared by encompassing tests against the General Unrestricted Model (GUM):

```@example ols_wls
cand_names = ["const", "educ", "exper", "expersq", "age", "city", "unem", "motheduc", "fatheduc"]
X_cand = hcat(ones(mroz_w.N_obs), mroz_w[:, "educ"], mroz_w[:, "exper"],
              mroz_w[:, "expersq"], mroz_w[:, "age"], mroz_w[:, "city"],
              mroz_w[:, "unem"], mroz_w[:, "motheduc"], mroz_w[:, "fatheduc"])
sel = select_variables(mroz_w[:, "lwage"], X_cand;
                       method=:gets, criterion=:bic, keep=[1],
                       varnames=cand_names)
report(sel)
```

## Options

### Least Squares Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `cov_type` | `Symbol` | `:hc1` | Covariance estimator: `:ols`, `:hc0`, `:hc1`, `:hc2`, `:hc3`, `:cluster`, or `:conley`. |
| `weights` | `Union{Nothing,AbstractVector}` | `nothing` | Strictly positive WLS observation weights (`nothing` fits OLS). |
| `varnames` | `Union{Nothing,Vector{String}}` | `nothing` | Regressor labels matching the columns of `X`. |
| `clusters` | `Union{Nothing,AbstractVector}` | `nothing` | Cluster membership vector required when `cov_type = :cluster`. |
| `coords` | `Union{Nothing,AbstractMatrix}` | `nothing` | Spatial coordinate matrix (`n × d`) required for `:conley` or `conley_se`. |
| `cutoff` | `Real` | `0.0` | Distance threshold for Conley spatial kernel weighting. |
| `conley_kernel` | `Symbol` | `:bartlett` | Spatial decay kernel on `estimate_reg`: `:bartlett` or `:uniform`. |
| `conley_metric` | `Symbol` | `:euclidean` | Distance metric on `estimate_reg`: `:euclidean` or `:haversine` (km). |
| `time` | `Union{Nothing,AbstractVector}` | `nothing` | Optional time indices for spatial-and-temporal HAC estimation. |
| `time_cutoff` | `Int` | `0` | Temporal lag truncation when `time` is provided. |
| `conley_psd` | `Bool` | `true` | Enforce positive semi-definiteness of the Conley meat via eigenvalue clipping. |
| `collinearity` | `Symbol` | `:omit` | Rank-deficiency policy: `:omit` collinear columns via pivoted QR or `:error`. |
| `depvar` | `String` | `"y"` | Dependent variable label displayed in `report`. |
| `intercept` | `Bool` | `true` | Prepend a constant column when calling the `CrossSectionData` method. |

### Wild Cluster Bootstrap Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `n_boot` | `Int` | `999` | Wild cluster bootstrap replications (enumerated exactly when ``2^G \le \texttt{n\_boot}``). |
| `weights` | `Symbol` | `:rademacher` | Cluster weight distribution: `:rademacher` (`±1`) or `:webb` (6-point). |
| `imposenull` | `Bool` | `true` | Impose the null hypothesis during resampling (WCR vs. WCU). |
| `ci` | `Bool` | `true` | Compute test-inverted wild bootstrap confidence interval. |
| `conf_level` | `Real` | `0.90` | Nominal confidence level (`DEFAULT_CI_MICRO`) for the inverted interval. |
| `ci_gridpoints` | `Int` | `25` | Grid resolution for confidence-interval test inversion. |
| `enumerate` | `Union{Nothing,Bool}` | `nothing` | Override exact Rademacher enumeration (`nothing` auto-detects). |
| `seed` | `Union{Integer,Nothing}` | `nothing` | Integer seed overriding `rng` for reproducible bootstrap draws. |

### Variable Selection Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:bidirectional` | Variable selection search: `:forward`, `:backward`, `:bidirectional`, `:best_subset`, or `:gets`. |
| `criterion` | `Symbol` | `:pvalue` | Selection criterion: `:pvalue`, `:aic`, or `:bic`. |
| `p_enter` | `Real` | `0.05` | Entry significance threshold for forward and bidirectional steps. |
| `p_remove` | `Real` | `0.10` | Removal significance threshold for backward and bidirectional steps. |
| `p_gets` | `Real` | `0.05` | Individual t-test significance threshold inside GETS reduction paths. |
| `diag_level` | `Real` | `0.05` | Diagnostic test gate significance level in GETS search. |
| `bg_lags` | `Int` | `1` | Breusch–Godfrey autocorrelation lag order in GETS diagnostics. |
| `keep` | `Union{Nothing,AbstractVector}` | `nothing` | Column indices locked into every candidate model (e.g., `[1]` for the intercept). |

## Stored Results

| Result Type | Key Fields | Accessors and Verbs |
|---|---|---|
| `RegModel{T}` | `y`, `X`, `beta`, `vcov_mat`, `residuals`, `fitted`, `ssr`, `tss`, `r2`, `adj_r2`, `f_stat`, `f_pval`, `loglik`, `aic`, `bic`, `varnames`, `method`, `cov_type`, `weights`, `omitted`, `depvar` | `report`, `coef`, `vcov`, `stderror`, `confint`, `residuals`, `fitted`, `predict`, `r2`, `adjr2`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual`, `vif`, `influence_stats`, `conley_se`, `wild_cluster_bootstrap`, `plot_result` |
| `WildClusterBootstrap{T}` | `coefname`, `coefindex`, `estimate`, `null_value`, `t_stat`, `p_value`, `p_value_equaltail`, `p_value_asymptotic`, `ci_lower`, `ci_upper`, `level`, `t_boot`, `n_boot`, `n_clusters`, `weighttype`, `imposenull`, `enumerated`, `manifest` | `report` |
| `InfluenceStats{T}` | `hat`, `student_internal`, `student_external`, `dffits`, `cooksd`, `dfbetas`, `sigma`, `high_leverage`, `influential`, `varnames`, `n`, `k` | `report` |
| `SelectionResult{T}` | `method`, `criterion`, `selected`, `keep`, `varnames`, `path`, `terminal_models`, `encompassing_f`, `encompassing_pval`, `encompassing_df`, `final`, `n_gum` | `report` |

## Methodology

### Pivoted QR Sandwich Estimation

[`estimate_reg`](@ref) solves weighted least squares via column-pivoted QR factorization and forms ``(X'WX)^{-1}`` directly from the same active pivoted-QR factor rather than falling back to an incompatible pseudoinverse, preserving numerical accuracy when regressors differ sharply in scale [greene2018](@cite). Collinearity screening evaluates column-equilibrated condition numbers so pure unit rescaling never triggers false rank-deficiency errors; under `collinearity = :omit` (available across OLS/WLS, IV, quantile, robust, binary/count/censored/truncated LDV, panel IV, SUR, and 3SLS estimators), rank-deficient columns are detected in original column order, excluded from the reduced solve with a summary warning, and re-embedded into full ``k``-length `beta` and ``k \times k`` `vcov_mat` arrays with `omitted[j] = true` flags and `NaN` standard errors, test statistics, p-values, and confidence bounds in `coef_table` and `DataFrame` output. Tiny negative round-off variances on covariance diagonals map to `0.0`, while genuinely negative or non-finite diagonal variances map to `NaN` rather than silently clamping to zero.

Leverage-adjusted heteroskedasticity-consistent estimators scale squared residuals using the diagonal of the projection matrix ``h_{ii} = w_i x_i' (X' W X)^{-1} x_i``:

```math
\hat{S}_{\text{HC}} = \sum_{i=1}^{n} \omega_i \hat{u}_i^2 x_i x_i', \qquad
\omega_i =
\begin{cases}
1 & \text{HC0}, \\
\frac{n}{n - k} & \text{HC1}, \\
(1 - h_{ii})^{-1} & \text{HC2}, \\
(1 - h_{ii})^{-2} & \text{HC3}
\end{cases}
```

where:
- ``\hat{u}_i = y_i - x_i'\hat{\beta}`` is the OLS residual (multiplied by ``w_i`` under WLS),
- ``h_{ii} \in [0, 1)`` is the ``i``-th leverage diagonal element,
- HC3 corresponds to a jackknife approximation and maintains superior finite-sample coverage when high-leverage observations are present [wooldridge2010](@cite).

### Influence Diagnostics

[`influence_stats`](@ref) computes hat diagonals ``h_{ii}``, internally and externally studentized residuals, DFFITS, Cook's distance ``D_i = \frac{\hat{u}_i^2}{k \hat{\sigma}^2} \frac{h_{ii}}{(1 - h_{ii})^2}``, and DFBETAS, flagging observations with ``h_{ii} > 2k/n`` (`high_leverage`) or ``D_i > 4/n`` (`influential`) [belsley_kuh_welsch1980](@cite), [cook1977](@cite). [`wild_cluster_bootstrap`](@ref) perturbs cluster residuals ``\tilde{u}_g`` by independent cluster-level auxiliary weights ``v_g^*`` (Rademacher ``\{-1, +1\}`` or Webb 6-point), evaluates studentized cluster t-statistics across draws, and inverts the symmetric bootstrap p-value function over `ci_gridpoints` points.

### Error Diagnostics

- `ArgumentError`: thrown when `size(X, 1) != length(y)`, `n <= k`, `cov_type` is unrecognized, `clusters` is missing or mismatched under `:cluster` or `wild_cluster_bootstrap`, `coords` is missing or mismatched under `:conley`, any WLS weight is non-positive, `G < 2` clusters are supplied to `wild_cluster_bootstrap`, or invalid `method`/`criterion`/`keep` options are passed to `select_variables`.
- `SingularSystemError`: thrown when all regressor columns are zero or collinear (`k_eff == 0`), or when `collinearity = :error` encounters a rank-deficient design matrix.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Instrumental Variables Regression](@ref instrumental_variables), [Quantile Regression](@ref quantile_regression), [Penalized Regression](@ref penalized_regression), [Outlier-Robust Regression](@ref robust_regression), [Simultaneous Equation Systems](@ref equation_systems), [Static Linear Panel Models](@ref static_panel), [Regression Econometrics API](@ref api_regression).

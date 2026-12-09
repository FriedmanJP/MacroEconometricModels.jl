# [VECM & Dynamic Panel VAR](@id vecm_pvar)

Vector error correction models (VECMs) preserve long-run cointegrating equilibria among non-stationary ``I(1)`` time series while separating permanent common trends from transitory dynamics [johansen1991, johansen1995, king_plosser_stock_watson1991](@cite). Dynamic Panel VARs (PVARs) extend vector autoregressions to cross-sectional panels with unobserved unit fixed effects using Arellano–Bond first-difference GMM, Blundell–Bond system GMM, forward orthogonal deviations, and Windmeijer-corrected robust covariance estimation [holtz_eakin1988, arellano_bond1991, blundell_bond1998, windmeijer2005](@cite).

## Syntax

```julia
# Cointegrated VECM estimation, rank selection, conversion, and structural VECM
r_opt = select_vecm_rank(Y, p; criterion=:trace, significance=0.05, deterministic=:constant)
vecm  = estimate_vecm(Y, p; rank=:auto, deterministic=:constant, method=:johansen,
                      significance=0.05, varnames=nothing, dates=nothing)
var_m = to_var(vecm)
svec  = identify_svec(vecm; shock_names=nothing, long_run_zeros=nothing,
                      short_run_zeros=nothing, pattern=nothing,
                      n_starts=5, max_iter=400, rng=Random.default_rng(), seed=nothing)
pt    = permanent_transitory(vecm; method=:gonzalo_ng)

# VECM inference, restriction tests, innovation accounting, and level forecasting
gc    = test_granger(vecm, cause, effect)
rt_b  = test_beta_restriction(vecm, H)
rt_a  = test_alpha_restriction(vecm, A)
rt_we = test_weak_exogeneity(vecm, vars)
rt_kb = test_known_beta(vecm, b)
rt_jt = test_joint_restriction(vecm, H, A; max_iter=1000, tol=1e-8)
ir_v  = irf(svec, horizon)
fv_v  = fevd(svec, horizon)
fc_v  = forecast(vecm, h; ci_method=:none, n_boot=500, conf_level=0.68,
                 rng=Random.default_rng(), seed=nothing)

# Dynamic Panel VAR (FD-GMM, System GMM, FE-OLS) and diagnostics
pvar  = estimate_pvar(pd, p; dependent_vars=nothing, predet_vars=String[],
                      exog_vars=String[], transformation=:fd, steps=:two_step,
                      system_instruments=false, system_constant=true,
                      min_lag_endo=2, max_lag_endo=99, collapse=false,
                      pca_instruments=false, pca_max_components=0, max_iter=100)
p_fe  = estimate_pvar_feols(pd, p; dependent_vars=nothing, predet_vars=String[],
                            exog_vars=String[])
hj    = test_hansen_j(pvar)
mmsc  = select_gmm_mmsc(pvar; hq_criterion=2.1)
lsel  = select_pvar_lags(pd, max_p; dependent_vars=nothing, collapse=true)
stab  = check_stability(pvar)
ir_p  = irf(pvar, horizon; method=:oirf, ci_method=:none, n_boot=500, conf_level=0.68,
            seed=nothing, rng=Random.default_rng())
fv_p  = fevd(pvar, horizon)
```

## Quick Start

```@setup vecm_pvar
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(202605)
vsim = dgp_vecm(rng; T=120, burn=50)
Y_coint = vsim.Y
vnames = ["Output", "Cons", "Inv"]

psim = dgp_panel_var(rng; A1=[0.6 0.12; 0.08 0.55], N=20, T=12, burn=20)
df_p = DataFrame(psim.Y, ["y1", "y2"])
df_p.id = psim.id
df_p.time = psim.time
pd = PanelData(df_p, :id, :time)
```

Estimate a rank-1 VECM via Johansen MLE and inspect the cointegrating structure:

```@example vecm_pvar
r_sel = select_vecm_rank(Y_coint, 2; criterion=:trace, significance=0.05)
vecm_fit = estimate_vecm(Y_coint, 2; rank=1, varnames=vnames)
report(vecm_fit)
```

Fit a two-step System-GMM Panel VAR with collapsed instruments and check dynamic stability:

```@example vecm_pvar
pvar_sys = estimate_pvar(pd, 1; system_instruments=true, steps=:two_step, collapse=true)
stab_sys = check_stability(pvar_sys)
(rank_selected=r_sel, pvar_stable=stab_sys.is_stable,
 max_modulus=round(maximum(stab_sys.moduli); digits=4))
```

## Specification & Usage

### Cointegrated VECM, Johansen Restrictions, and Levels Conversion

For an ``n``-dimensional ``I(1)`` system with cointegrating rank ``r \in \{0, 1, \ldots, n\}``, `estimate_vecm` represents the ``p``-lag levels VAR in error-correction form [johansen1995, lutkepohl2005](@cite):

```math
\Delta y_t = \alpha \beta' y_{t-1} + \sum_{i=1}^{p-1} \Gamma_i \Delta y_{t-i} + \mu + u_t, \qquad \Pi = \alpha \beta', \qquad u_t \sim (0, \Sigma_u)
```

where:
- ``\beta \in \mathbb{R}^{n \times r}`` collects Phillips-normalized cointegrating vectors spanning the stationary long-run equilibria ``\beta' y_{t-1}``,
- ``\alpha \in \mathbb{R}^{n \times r}`` contains equation adjustment speeds pulling deviations back toward equilibrium,
- ``\Gamma_1, \ldots, \Gamma_{p-1} \in \mathbb{R}^{n \times n}`` govern short-run difference dynamics and ``\mu`` captures deterministic terms (`:none`, `:constant`, or `:trend`, plus Johansen cases `1`–`5`),
- `to_var(vecm)` recovers the exact levels VAR representation ``A_1 = \Pi + I_n + \Gamma_1``, ``A_i = \Gamma_i - \Gamma_{i-1}``, ``A_p = -\Gamma_{p-1}``.

Johansen likelihood-ratio tests (`test_beta_restriction`, `test_alpha_restriction`, `test_weak_exogeneity`, `test_known_beta`, `test_joint_restriction`) test linear constraints on ``\beta`` and ``\alpha`` and return a re-estimated `restricted_model` ready for downstream innovation accounting [johansen_juselius1990](@cite); `test_granger` reports short-run (``\Gamma``), long-run (``\alpha``), and strong (joint) Granger causality [granger1969](@cite):

```@example vecm_pvar
we_inv = test_weak_exogeneity(vecm_fit, "Inv")
H_beta = [1.0 0.0; -1.0 0.0; 0.0 1.0]
br_res = test_beta_restriction(vecm_fit, H_beta)
kb = test_known_beta(vecm_fit, reshape([1.0, -1.0, 0.0], 3, 1))
gc = test_granger(vecm_fit, 1, 2)
var_lev = to_var(vecm_fit)
(we_pvalue=round(we_inv.pvalue; digits=4),
 beta_restr_pvalue=round(br_res.pvalue; digits=4),
 known_beta_pvalue=round(kb.pvalue; digits=4),
 granger_strong_p=round(gc.strong_pvalue; digits=4),
 var_lags=nlags(var_lev))
```

In this DGP, `Inv` has zero adjustment weight (``\alpha_3 = 0``), so `test_weak_exogeneity` fails to reject weak exogeneity, and `test_known_beta` corroborates the theoretical ``(1, -1, 0)'`` spread.

### Structural VECM (SVEC) and Permanent–Transitory Decomposition

With ``r`` cointegrating relations, Granger's representation theorem implies ``n - r`` independent permanent shocks (common trends) and ``r`` transitory shocks with zero long-run cumulative effect [king_plosser_stock_watson1991, warne1993, gonzalo_ng2001](@cite):

```math
\Xi = \beta_\perp \left(\alpha_\perp' \Psi \beta_\perp\right)^{-1} \alpha_\perp', \qquad \Psi = I_n - \sum_{i=1}^{p-1} \Gamma_i, \qquad \Xi B_0 = \begin{bmatrix} C_{\mathrm{perm}} & 0_{n \times r} \end{bmatrix}
```

where:
- ``\alpha_\perp, \beta_\perp \in \mathbb{R}^{n \times (n - r)}`` are orthogonal complements satisfying ``\alpha' \alpha_\perp = 0`` and ``\beta' \beta_\perp = 0``,
- ``\Xi`` is the rank-``(n - r)`` long-run impact matrix of reduced-form shocks,
- ``B_0 = L Q`` is the structural impact matrix whose leading ``n - r`` columns drive permanent trends and trailing ``r`` columns are strictly transitory.

`identify_svec` solves the just-identified KPSW system in closed form via the Gonzalo–Ng transformation ``G = [\alpha_\perp'; \beta']`` (or via concentrated ML when custom `long_run_zeros`, `short_run_zeros`, or `pattern` restrictions are supplied), while `permanent_transitory` decomposes observed levels into permanent and transitory components (`method=:gonzalo_ng` or `:kpsw`):

```@example vecm_pvar
svec_res = identify_svec(vecm_fit; shock_names=["Perm1", "Perm2", "Trans"])
pt_gn = permanent_transitory(vecm_fit; method=:gonzalo_ng)
ir_svec = irf(svec_res, 12)
fv_svec = fevd(svec_res, 12)
fc_vecm = forecast(vecm_fit, 6; ci_method=:bootstrap, n_boot=19, rng=rng)
report(svec_res)
```

![Structural VECM permanent and transitory impulse responses](assets/plots/vecm_irf.svg)
![Structural VECM permanent and transitory impulse responses (dark)](assets/plots/vecm_irf_dark.svg)

![VECM forecast error variance decomposition across horizons](assets/plots/vecm_fevd.svg)
![VECM forecast error variance decomposition across horizons (dark)](assets/plots/vecm_fevd_dark.svg)

![VECM multi-step levels forecast preserving cointegrating equilibrium](assets/plots/forecast_vecm.svg)
![VECM multi-step levels forecast preserving cointegrating equilibrium (dark)](assets/plots/forecast_vecm_dark.svg)

Permanent shocks settle to the non-zero columns of ``\Xi B_0`` in `ir_svec`, while the transitory shock (`Trans`) dies out to zero asymptotically; `forecast(vecm_fit, 6)` iterates the error-correction recursion directly in levels so cointegrated series never drift apart over long horizons.

### Dynamic Panel VAR (FD-GMM, System GMM, and FE-OLS)

A ``p``-lag Dynamic Panel VAR models ``m`` endogenous variables across ``N`` cross-sectional units observed over ``T_i`` periods with unobserved unit-specific fixed effects ``\mu_i`` [holtz_eakin1988, arellano_bond1991, blundell_bond1998](@cite):

```math
y_{i,t} = \sum_{\ell=1}^{p} A_\ell y_{i,t-\ell} + B_x x_{i,t} + \mu_i + \varepsilon_{i,t}, \qquad \hat{\Phi}_{\mathrm{GMM}} = \left(\sum_i X_i' Z_i \, W \, Z_i' X_i\right)^{-1} \left(\sum_i X_i' Z_i \, W \, Z_i' Y_i\right)
```

where:
- ``y_{i,t} \in \mathbb{R}^m`` are endogenous panel outcomes, ``x_{i,t}`` collects optional predetermined (`predet_vars`) and strictly exogenous (`exog_vars`) regressors, and ``\mu_i`` are unit fixed effects eliminated by first-differencing (`transformation=:fd`) or forward orthogonal deviations (`transformation=:fod`),
- ``Z_i`` contains lagged level instruments for differenced equations (FD-GMM, `system_instruments=false`) plus lagged difference instruments for level equations (System GMM, `system_instruments=true`), optionally compressed via `collapse=true` or `pca_instruments=true` to prevent instrument proliferation,
- ``W`` is the one-step (`:one_step`), two-step optimal (`:two_step` with Windmeijer finite-sample SE correction [windmeijer2005](@cite)), or iterated (`:m_step`) GMM weighting matrix.

Instrument validity is tested via Hansen's ``J``-test (`test_hansen_j` [hansen1982](@cite)), lag order is selected via Andrews–Lu MMSC (`select_gmm_mmsc`, `select_pvar_lags` [andrews_lu2001](@cite)), and structural dynamics are analyzed via orthogonalized or Pesaran–Shin generalized IRFs (`irf` [pesaran_shin1998](@cite)), `fevd`, and companion eigenvalue `check_stability`:

```@example vecm_pvar
pvar_fd = estimate_pvar(pd, 1; transformation=:fod, steps=:two_step, collapse=true)
pvar_fe = estimate_pvar_feols(pd, 1)
hj_fd = test_hansen_j(pvar_fd)
mmsc_fd = select_gmm_mmsc(pvar_fd)
lag_sel = select_pvar_lags(pd, 2; transformation=:fod, steps=:two_step, collapse=true)
ir_pvar = irf(pvar_fd, 8; method=:oirf)
girf_pvar = irf(pvar_fd, 8; method=:girf)
fv_pvar = fevd(pvar_fd, 8)
report(hj_fd)
```

```@example vecm_pvar
(best_bic_lag=lag_sel.best_bic, mmsc_bic=round(mmsc_fd.bic; digits=2),
 fod_a11=round(pvar_fd.Phi[1, 1]; digits=3),
 feols_a11=round(pvar_fe.Phi[1, 1]; digits=3),
 oirf_h1=round(ir_pvar.values[2, 2, 1]; digits=4),
 girf_h1=round(girf_pvar.values[2, 2, 1]; digits=4))
```

![Panel VAR orthogonalized impulse responses](assets/plots/pvar_irf.svg)
![Panel VAR orthogonalized impulse responses (dark)](assets/plots/pvar_irf_dark.svg)

![Panel VAR companion eigenvalue stability circle](assets/plots/pvar_stability.svg)
![Panel VAR companion eigenvalue stability circle (dark)](assets/plots/pvar_stability_dark.svg)

Collapsing the instrument matrix keeps instrument counts below the cross-sectional dimension ``N``, avoiding finite-sample overfitting of the two-step weighting matrix and preserving the nominal size of `test_hansen_j`. For large-``T`` panels where Nickell bias is negligible, `estimate_pvar_feols` provides within-demeaned OLS with unit-clustered standard errors.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `rank` | `Union{Symbol,Int}` | `:auto` | Cointegrating rank ``r`` in `estimate_vecm` (`:auto` selects via Johansen trace test). |
| `deterministic` | `Union{Symbol,Int}` | `:constant` | VECM deterministic specification (`:none`, `:constant`, `:trend`, or Johansen cases `1`–`5`). |
| `method` | `Symbol` | `:johansen` | VECM estimator (`:johansen` or `:engle_granger`); `:gonzalo_ng`/`:kpsw` on `permanent_transitory`; `:oirf`/`:girf` on `irf(::PVARModel)`. |
| `significance` | `Real` | `0.05` | Significance level for automatic rank selection in `estimate_vecm` / `select_vecm_rank`. |
| `criterion` | `Symbol` | `:trace` | Johansen rank test in `select_vecm_rank` (`:trace` or `:max_eigen`). |
| `long_run_zeros` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` matrix (`0` fixed, `NaN` free) of long-run zeros on ``\Xi B_0`` in `identify_svec`. |
| `short_run_zeros` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n \times n`` matrix (`0` fixed, `NaN` free) of impact zeros on ``B_0`` in `identify_svec`. |
| `ci_method` | `Symbol` | `:none` | Interval estimator on `forecast(::VECMModel)` (`:none`, `:bootstrap`, `:simulation`) and `irf(::PVARModel)` (`:none`, `:bootstrap`). |
| `n_boot` | `Int` | `500` | Bootstrap or simulation replications on `forecast(::VECMModel)` and `irf(::PVARModel)`. |
| `conf_level` | `Real` | `0.68` | Confidence interval coverage (`DEFAULT_CI_MACRO`). |
| `transformation` | `Symbol` | `:fd` | Panel fixed-effect transform in `estimate_pvar` (`:fd` first differences or `:fod` forward orthogonal deviations). |
| `steps` | `Symbol` | `:two_step` | PVAR GMM weighting step (`:one_step`, `:two_step` with Windmeijer SEs, or `:m_step` iterated). |
| `system_instruments` | `Bool` | `false` | Enable Blundell–Bond System GMM level-equation instruments in `estimate_pvar`. |
| `system_constant` | `Bool` | `true` | Include a constant in the System GMM level equation. |
| `min_lag_endo` | `Int` | `2` | Minimum instrument lag depth for endogenous variables in `estimate_pvar`. |
| `max_lag_endo` | `Int` | `99` | Maximum instrument lag depth (`99` uses all available lags). |
| `collapse` | `Bool` | `false` | Collapse GMM instrument columns across time periods to prevent instrument proliferation. |
| `pca_instruments` | `Bool` | `false` | Apply principal-component compression to the PVAR instrument matrix. |
| `pca_max_components` | `Int` | `0` | Cap on retained instrument principal components (`0` selects automatically). |
| `hq_criterion` | `Real` | `2.1` | Penalty scale ``Q > 2`` for MMSC-HQIC in `select_gmm_mmsc`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `VECMModel{T}` | `Y`, `p`, `rank`, `alpha`, `beta`, `Pi`, `Gamma`, `mu`, `U`, `Sigma`, `aic`, `bic`, `hqic`, `loglik`, `deterministic`, `method`, `johansen_result`, `varnames`, `dates` | `to_var`, `cointegrating_rank`, `identify_svec`, `permanent_transitory`, `test_granger`, `test_beta_restriction`, `test_weak_exogeneity`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `report` |
| `SVECResult{T}` | `B0`, `Q`, `Xi`, `n_permanent`, `vecm`, `identification`, `shock_names` | `point_estimate`, `irf`, `fevd`, `historical_decomposition`, `report` |
| `VECMForecast{T}` | `levels`, `differences`, `ci_lower`, `ci_upper`, `horizon`, `ci_method`, `conf_level`, `varnames`, `dates` | `point_forecast`, `lower_bound`, `upper_bound`, `forecast_horizon`, `report`, `plot_result` |
| `VECMGrangerResult{T}` | `short_run_stat`, `short_run_pvalue`, `short_run_df`, `long_run_stat`, `long_run_pvalue`, `long_run_df`, `strong_stat`, `strong_pvalue`, `strong_df`, `cause_var`, `effect_var` | `report` |
| `VECMRestrictionTest{T}` | `kind`, `lr_stat`, `df`, `pvalue`, `rank`, `description`, `beta_restricted`, `beta_unrestricted`, `eigenvalues_restricted`, `eigenvalues_unrestricted`, `converged`, `restricted_model` | `report` |
| `PVARModel{T}` | `Phi`, `Sigma`, `se`, `pvalues`, `m`, `p`, `n_predet`, `n_exog`, `varnames`, `method`, `transformation`, `steps`, `n_groups`, `n_periods`, `n_obs`, `n_instruments`, `instruments`, `residuals_transformed`, `weighting_matrix`, `coef_vcov`, `manifest` | `coef`, `vcov`, `stderror`, `confint`, `nobs`, `dof`, `test_hansen_j`, `select_gmm_mmsc`, `check_stability`, `is_stationary`, `irf`, `fevd`, `report` |
| `PVARStability{T}` | `eigenvalues`, `moduli`, `is_stable` | `report`, `plot_result` |
| `PVARTestResult{T}` | `test_name`, `statistic`, `pvalue`, `df`, `n_instruments`, `n_params` | `pvalue`, `report` |

## Methods & Formulas

- **Johansen reduced-rank MLE and restriction tests**: `estimate_vecm` solves the generalized eigenvalue pencil ``|\lambda S_{11} - S_{10} S_{00}^{-1} S_{01}| = 0`` and Phillips-normalizes the leading ``r`` rows of ``\hat{\beta}`` to ``I_r`` (`method=:engle_granger` provides bivariate rank-1 OLS two-step estimation [engle_granger1987](@cite)). Closed-form restricted eigenproblems yield exact ``\mathrm{LR} = T_{\mathrm{eff}} \sum_{i=1}^{r} \log[(1 - \lambda_i^*) / (1 - \lambda_i)] \sim \chi^2(\mathrm{df})`` for `test_beta_restriction`, `test_alpha_restriction`, `test_weak_exogeneity`, and `test_known_beta`, while `test_joint_restriction` runs the Johansen alternating switching MLE.
- **KPSW SVEC identification**: Under default identification, `identify_svec` constructs ``G = [\alpha_\perp'; \beta']``, computes ``B_0 = G^{-1}\operatorname{chol}(G\Sigma G')``, and QR-rotates the leading ``n - r`` permanent columns so ``\Xi B_0`` is lower-triangular on the permanent block and identically zero on the ``r`` transitory columns. Passing `ci_method=:bootstrap` or `:theoretical` to `irf(vecm, H; method=:svec)` throws `ArgumentError` rather than injecting a frozen SVEC rotation into levels-VAR resamples.
- **PVAR GMM weighting and MMSC**: One-step FD-GMM uses the Arellano–Bond tridiagonal covariance weight ``H`` (`2` on diagonal, `-1` on off-diagonals) while FOD uses ``I``; two-step GMM forms the cluster-robust optimal weight and applies Windmeijer's (2005) finite-sample variance correction. `select_gmm_mmsc` evaluates ``\mathrm{MMSC\text{-}BIC} = J - (c - b)\log n``, ``\mathrm{MMSC\text{-}AIC} = J - 2(c - b)``, and ``\mathrm{MMSC\text{-}HQIC} = J - Q(c - b)\log\log n`` from `test_hansen_j`.
- **Diagnostics and error conditions**: Rank outside ``0:n``, collinear VECM series, singular ``S_{11}`` or zero ``\Sigma`` (`SingularSystemError`), restriction tests on rank-0 VECMs, or applying `test_hansen_j` to FE-OLS throw descriptive errors. `estimate_pvar` warns whenever `n_instruments > n_groups` (instrument proliferation) or companion maximum modulus ``\ge 0.999``.

## References

- Andrews & Lu (2001): [andrews_lu2001](@cite)
- Arellano & Bond (1991): [arellano_bond1991](@cite)
- Blundell & Bond (1998): [blundell_bond1998](@cite)
- Engle & Granger (1987): [engle_granger1987](@cite)
- Gonzalo & Ng (2001): [gonzalo_ng2001](@cite)
- Granger (1969): [granger1969](@cite)
- Hansen (1982): [hansen1982](@cite)
- Holtz-Eakin, Newey & Rosen (1988): [holtz_eakin1988](@cite)
- Johansen (1991): [johansen1991](@cite)
- Johansen (1995): [johansen1995](@cite)
- Johansen & Juselius (1990): [johansen_juselius1990](@cite)
- King, Plosser, Stock & Watson (1991): [king_plosser_stock_watson1991](@cite)
- Lütkepohl (2005): [lutkepohl2005](@cite)
- Pesaran & Shin (1998): [pesaran_shin1998](@cite)
- Warne (1993): [warne1993](@cite)
- Windmeijer (2005): [windmeijer2005](@cite)

**See also:** [VAR, Bayesian VAR, TVP-VAR & Quantile VAR](@ref var_bvar), [Structural VAR Identification](@ref svar_identification), [Cointegration Tests](@ref cointegration_tests), [ARDL, MIDAS & Cointegrating Regression](@ref ardl_midas_cointreg), [Panel Models](@ref panel_models), [Innovation Accounting](@ref innovation_accounting), [API Reference](@ref api_page).

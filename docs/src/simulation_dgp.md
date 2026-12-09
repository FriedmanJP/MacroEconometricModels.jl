# [Synthetic Data-Generating Processes](@id simulation_dgp)

The unified `dgp_*` simulation suite and paired `true_*` population-truth helpers (`src/data/dgp/`) generate reproducible synthetic datasets across multivariate VAR/SVAR/SSVARMA, cointegration and ARDL, univariate ARIMA and state-space, volatility and MIDAS, factor and quantile-factor panels, regime-switching, local projections, cross-section/panel/DiD, and GMM/DSGE workflows. Every simulator accepts an explicit `rng::AbstractRNG` (defaulting to `Xoshiro` via `seed`), discards a stationary burn-in for dynamic processes, and returns a `NamedTuple` bundling the simulated observations with exact population parameters, shocks, latent paths, and closed-form moments.

```@setup sim_dgp
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Shared reproducibility contract across all dgp_* simulators
sim = dgp_<family>(rng::AbstractRNG=Random.default_rng(); ..., seed=nothing)

# VAR, non-Gaussian/heteroskedastic SVAR, Strong SVARMA & analytic VAR truth
dgp_var(rng; A, B0=nothing, Sigma=nothing, c=nothing, T=500, burn=200, seed=nothing)
dgp_nongaussian_var(rng; A, B0, dist=:student_t, nu=5.0, T=1000, burn=200, seed=nothing)
dgp_heteroskedastic_var(rng; A, B0, kind=:markov, Lambda, T=1000, burn=200, seed=nothing)
dgp_ssvarma(rng; T=400, mu=nothing, Phi=nothing, Theta=nothing, C=nothing,
            dist=:student_t, nu=5.0, skew=0.0, burn=200, tol=1e-8, seed=nothing)
true_lyapunov_gamma0(A, Sigma);  true_var_irf(A, B0, H);  true_var_fevd(A, B0, H)
true_var_hd(A, B0, eps; c=nothing)

# Cointegration, ARDL, NARDL, panel VAR & PMG
dgp_vecm(rng; alpha, beta, Gamma, mu=nothing, Sigma=nothing, T=400, burn=200, seed=nothing)
dgp_cointreg(rng; beta=[2.0, -1.0], T=500, endog_rho=0.7, sigma_u=1.0, spurious=false, seed=nothing)
dgp_panel_var(rng; A1, N=30, T=25, mu_sd=1.0, Sigma=nothing, burn=50, seed=nothing)
dgp_ardl(rng; phi=0.6, beta0=0.8, beta1=0.4, rho_x=0.7, c=0.5, T=300, burn=100, seed=nothing)
dgp_nardl(rng; phi=0.6, beta_pos=0.9, beta_neg=0.3, rho_x=0.7, T=300, burn=100, seed=nothing)
dgp_pmg(rng; theta=1.5, N=20, T=50, homogeneous=true, burn=50, seed=nothing)

# Univariate ARIMA, trend-cycle, spectral, state-space & hypothesis-test pairs
dgp_arima(rng; phi=Float64[], theta=Float64[], d=0, Phi=Float64[], Theta=Float64[],
          s=0, c=0.0, sigma=1.0, T=500, burn=200, seed=nothing)
dgp_trend_cycle(rng; trend=:rw, drift=0.1, period=16.0, rho=0.9, T=400, seed=nothing)
dgp_ar2_peak(rng; period=8.0, modulus=0.9, sigma=1.0, T=1000, burn=200, seed=nothing)
dgp_lagged_pair(rng; d=3, gain=2.0, T=1000, burn=200, seed=nothing)
dgp_state_space(rng; Z=[1.0;;], H=[0.5;;], T_mat=[0.9;;], Q=[0.5;;], T=300, seed=nothing)
dgp_unit_root_pair(rng; kind=:adf, T=200, phi=0.5, break_at=0.5, deterministic=:constant,
                   rho=0.9, N=20, csd=false, seed=nothing)
true_arma_spectrum(phi, theta, sigma, freqs)

# Volatility, multivariate GARCH, MIDAS & regime switching
dgp_garch_family(rng; kind=:garch, omega=0.02, alpha=0.08, beta=0.88, gamma=0.06,
                 delta=1.5, d=0.4, theta=-0.05, mu=0.0, dist=:normal, nu=8.0,
                 T=3000, burn=500, seed=nothing)
dgp_sv(rng; mu=-0.5, phi=0.95, sigma_eta=0.2, rho_lev=0.0, nu=Inf, T=1500, burn=200, seed=nothing)
dgp_mgarch(rng; kind=:ccc, n_vars=2, T=1000, R=[1.0 0.4; 0.4 1.0], a=0.05, b=0.9,
           burn=200, seed=nothing)
dgp_midas(rng; m=3, K=12, T=200, theta=[-0.5], kind=:expalmon, beta=1.0, rho=0.5,
          sigma=0.5, seed=nothing)
dgp_regime_switching(rng; kind=:ms, T=600, burn=100, mu=(-1.0, 3.0), phi=0.4,
                     sigma=0.6, P=[0.9 0.1; 0.15 0.85], seed=nothing)

# Factors, mixed-frequency nowcasting, quantile factors, QFAVAR & infinite GDFM
dgp_dynamic_factors(rng; A, Lambda=nothing, r=2, p=1, N=40, T=400, Sigma_F=nothing,
                    idio=:iid, idio_ar=0.5, idio_sd=1.0, signal_share=0.7,
                    blocks=nothing, burn=200, seed=nothing)
dgp_mixed_frequency_panel(rng; A, Lambda_M=nothing, Lambda_Q=nothing, r=2, nM=10, nQ=2,
                          T=240, idio_ar=0.0, blocks=nothing, ragged=0,
                          ragged_target=false, burn=200, seed=nothing)
dgp_quantile_factors(rng; T=200, N=80, location_factors=1, scale_factors=1,
                     asym_factors=0, nu=2.0, idio_scale=1.0, loadings_scale=1.0,
                     r=nothing, seed=nothing)
dgp_qfavar(rng; T=250, N=40, r=2, p=1, n_key=1, nu=4.0, tail_amplification=1.5,
           burn=100, seed=nothing)
dgp_infinite_gdfm(rng; T=200, N=50, q=2, a_coef=0.5, b_coef=0.3, n_permanent=0,
                  signal_share=0.75, idio_ar=0.0, burn=100, seed=nothing)
true_mm_aggregate(F, Lambda_Q; weights=[1.0, 2.0, 3.0, 2.0, 1.0])

# Local projections, HAC, cross-section, panel, staggered DiD, GMM & DSGE
dgp_lp_iv(rng; T=400, pi1=1.5, theta=1.0, seed=nothing)
dgp_state_dependent_var(rng; A_exp, A_rec, B0, gamma=3.0, T=2000, burn=200, H=12, seed=nothing)
dgp_propensity(rng; beta_ps=[0.5, 0.3], tau=1.0, gamma_y=[0.7, -0.4],
               confounding=true, N=2000, seed=nothing)
dgp_hac(rng; rho=0.5, T=2000, k=1, x_first=false, seed=nothing)
dgp_cross_section(rng; kind=:ols, beta=[1.0, 0.5], N=1000, hetero=false,
                  cluster_rho=0.5, G=50, endog_rho=0.6, pi1=1.0, overid_k=2,
                  invalid_k=0, seed=nothing)
dgp_panel(rng; N=200, T=20, beta=[1.0, 0.5], sigma_u=1.0, sigma_e=1.0,
          corr_alpha_x=0.0, rho_ar=0.0, common_shock=false, hetero=false,
          dynamic_rho=0.0, kind=:linear, seed=nothing)
dgp_staggered_did(rng; cohorts=[6, 11, 16], tau, never_treated_share=0.3, N=300,
                  T=25, violate_pt=0.0, covariate_effect=0.0, cluster_rho=0.0, seed=nothing)
dgp_gmm(rng; kind=:iv, beta=[1.0, 0.5], N=1000, hetero=true, overid_k=2,
        invalid_k=0, pi1=1.0, seed=nothing)
dgp_pce_draws(rng, ce_point; sd=0.1, corr=0.0, n_draws=500, seed=nothing)
dgp_dsge_observed(rng, y_clean; H=nothing, trends=nothing, seed=nothing)
true_logit_ame(X, beta);  true_probit_ame(X, beta)
```

## Quick Start

Simulate a 3-variable stationary VAR(1) with `Xoshiro` seeding, wrap the output in `TimeSeriesData`, estimate the model, and check recovery against `sim.Sigma` and `true_var_irf`:

```@example sim_dgp
sim_v = dgp_var(Xoshiro(101); T=300)
ts_v = TimeSeriesData(sim_v.Y; varnames=["y1", "y2", "y3"], frequency=Quarterly)
fit_v = estimate_var(ts_v, 1)
report(fit_v)
```

Compare estimated Cholesky impulse responses to exact population IRFs and check bit-for-bit reproducibility via explicit `seed`:

```@example sim_dgp
irf_est = irf(fit_v, 9; method=:cholesky).values
irf_pop = true_var_irf(sim_v.A, sim_v.B0, 8)
sim_a = dgp_var(; T=50, seed=42)
sim_b = dgp_var(Xoshiro(42); T=50)
(max_sigma_err = round(maximum(abs.(fit_v.Sigma .- sim_v.Sigma)); digits=3),
 max_irf_err = round(maximum(abs.(irf_est .- irf_pop)); digits=3),
 seed_bit_identical = (sim_a.Y == sim_b.Y))
```

Generate heavy-tailed volatility (`dgp_garch_family`), a dynamic factor panel (`dgp_dynamic_factors`), and a staggered-adoption DiD panel (`dgp_staggered_did`) paired with known ground truth:

```@example sim_dgp
g_sim = dgp_garch_family(Xoshiro(202); kind=:garch, dist=:student_t, T=400, burn=100)
f_sim = dgp_dynamic_factors(Xoshiro(203); N=20, T=150, burn=50)
d_sim = dgp_staggered_did(Xoshiro(204); N=120, T=15, cohorts=[6, 10])
(garch_mean_h = round(mean(g_sim.h); digits=4),
 factor_dims = (size(f_sim.X), size(f_sim.F)),
 did_overall_att = round(d_sim.overall_att; digits=4))
```

## Specification & Usage

### Multivariate, Non-Gaussian SVAR & Cointegration DGPs

Dynamic linear multivariate simulators share the structural VAR/VARMA and vector error-correction representations [lutkepohl2005](@cite), [kilian_lutkepohl2017](@cite), [gourieroux_monfort_renne2020](@cite), [johansen1991](@cite):

```math
Y_t = \mu + \sum_{k=1}^{p} \Phi_k Y_{t-k} + \varepsilon_t + \sum_{j=1}^{q} \Theta_j \varepsilon_{t-j},
\qquad
\varepsilon_t = B_0 \Lambda_t^{1/2} \eta_t,
\qquad
\Delta Y_t = \alpha \beta' Y_{t-1} + \sum_{i=1}^{k} \Gamma_i \Delta Y_{t-i} + \mu + u_t
```

where:
- ``Y_t \in \mathbb{R}^n`` is the vector of simulated endogenous variables after discarding `burn` initial draws
- ``\Phi_k`` (or ``A_k`` in `dgp_var`) and ``\Theta_j`` are ``n \times n`` autoregressive and moving-average lag matrices
- ``B_0`` (or ``C`` in `dgp_ssvarma`) is the ``n \times n`` structural impact matrix with ``\Sigma = B_0 B_0'``
- ``\Lambda_t`` is the diagonal time-varying shock variance matrix in `dgp_heteroskedastic_var` (`:markov`, `:garch`, `:smooth`, `:external`; ``\Lambda_t = I_n`` otherwise)
- ``\eta_t`` are mutually and serially independent unit-variance structural shocks (Gaussian in `dgp_var`; `:student_t`, `:laplace`, `:mixture`, `:skew`, `:skew_normal`, `:ged` in `dgp_nongaussian_var` / `dgp_ssvarma`)
- ``\alpha, \beta \in \mathbb{R}^{n \times r}`` are the VECM loading and cointegrating matrices in `dgp_vecm`

`dgp_ssvarma` defaults to a bivariate mixed non-fundamental SVARMA(1, 1) benchmark inspired by [gourieroux_monfort_renne2020](@cite) with moving-average companion eigenvalues ``0.5`` and ``2.0`` (`regime == :mixed_nonfundamental`), enabling direct fundamentalness and Blaschke-root recovery benchmarks. Single-equation and panel cointegration simulators (`dgp_cointreg` with endogenous regressor innovations [phillips_hansen1990](@cite), [stock_watson1993](@cite), `dgp_ardl` [pesaran_shin_smith2001](@cite), `dgp_nardl` [shin_yu_greenwood_nimmo2014](@cite), `dgp_panel_var`, and `dgp_pmg` [pesaran_shin_smith1999](@cite)) return exact long-run multipliers (`theta`, `theta_pos`, `theta_neg`) alongside simulated paths.

```@example sim_dgp
sv_ng = dgp_nongaussian_var(rng; dist=:laplace, T=250, burn=100)
sv_het = dgp_heteroskedastic_var(rng; kind=:markov, T=250, burn=100)
sv_ma = dgp_ssvarma(rng; T=250, burn=100)
vc = dgp_vecm(rng; T=250, burn=100)
g0 = true_lyapunov_gamma0(sv_ng.A[1], sv_ng.Sigma)
fevd_h4 = true_var_fevd(sv_ng.A, sv_ng.B0, 4)
(ssvarma_regime = sv_ma.regime,
 ssvarma_ma_eigs = round.(abs.(sv_ma.ma_eigenvalues); digits=2),
 het_regimes = sort(unique(sv_het.path)),
 vecm_shape = size(vc.Y),
 fevd_row_sums = round.(vec(sum(fevd_h4[end, :, :]; dims=2)); digits=6),
 lyap_diag = round.(diag(g0); digits=3))
```

### Univariate, Volatility, Regime & Factor-Panel DGPs

Univariate, conditional-variance, and large-panel simulators span `dgp_arima` (AR, MA, ARMA, ARIMA, and seasonal SARIMA [box_jenkins1970](@cite)), `dgp_trend_cycle`, `dgp_ar2_peak`, `dgp_lagged_pair`, `dgp_state_space` [durbin_koopman2012](@cite), `dgp_unit_root_pair` (13 ``H_0``/``H_1`` test pairs), `dgp_garch_family` (9 GARCH variants [engle1982](@cite), [bollerslev1986](@cite), [nelson1991](@cite), [glosten_jagannathan_runkle1993](@cite), [ding_granger_engle1993](@cite), [baillie_bollerslev_mikkelsen1996](@cite)), `dgp_sv` [kim_shephard_chib1998](@cite), `dgp_mgarch` (`:ccc`, `:dcc`, `:bekk` [engle2002dcc](@cite), [engle_kroner1995](@cite)), `dgp_midas` [ghysels2007](@cite), and `dgp_regime_switching` (`:ms` [hamilton1989](@cite), `:setar` [tong1990](@cite), `:lstar`/`:estr` [terasvirta1994](@cite)).

High-dimensional panel DGPs generate dynamic factors (`dgp_dynamic_factors` [bai_ng2002](@cite)), mixed-frequency ragged-edge nowcasting panels (`dgp_mixed_frequency_panel`), quantile factor models with active location/scale/asymmetry blocks (`dgp_quantile_factors` [chen_dolado_gonzalo2021](@cite)), tail-amplifying quantile FAVARs (`dgp_qfavar` [korobilis_schroder2025](@cite)), and infinite-dimensional rational-filter GDFMs with optional ``I(1)`` permanent common trends (`dgp_infinite_gdfm` [forni_hallin_lippi_zaffaroni2015](@cite), [barigozzi_lippi_luciani2021](@cite)):

```math
X_{i,t} = \sum_{k=1}^{n_{\text{perm}}} \frac{b_{i,k}}{(1 - L)(1 - \alpha_{i,k} L)} u_{k,t}
+ \sum_{k=n_{\text{perm}}+1}^{q} \frac{b_{i,k}}{1 - \alpha_{i,k} L} u_{k,t} + e_{i,t},
\qquad
X_{it}^{\text{qfm}} = f_t^{\text{loc}\prime}\lambda_i^{\text{loc}} + \sigma_0\bigl(f_t^{\text{scale}\prime}\lambda_i^{\text{scale}}\bigr)e_{it}
```

where:
- ``X_{i,t}`` is the ``(t, i)`` entry of the `dgp_infinite_gdfm` panel with heterogeneous poles ``|\alpha_{i,k}| \le |a_{\text{coef}}| < 1``, impact loadings ``b_{i,k}``, ``q`` orthonormal dynamic shocks ``u_{k,t}``, and ``n_{\text{perm}}`` permanent ``I(1)`` trends
- ``X_{it}^{\text{qfm}}`` is the Chen–Dolado–Gonzalo quantile factor panel where scale factors vanish at the median ``\tau = 0.5`` (since ``Q_{0.5}(e_{it}) = 0``) and activate in the tails ``\tau \neq 0.5``

```@example sim_dgp
ar2 = dgp_ar2_peak(rng; period=8.0, modulus=0.85, T=300, burn=100)
spec_check = true_arma_spectrum(ar2.phi, Float64[], 1.0, ar2.freqs)
mf = dgp_mixed_frequency_panel(rng; nM=4, nQ=1, T=60, ragged=2, burn=50)
qfm = dgp_quantile_factors(rng; T=100, N=30, location_factors=1, scale_factors=1)
gdfm = dgp_infinite_gdfm(rng; T=100, N=25, q=2, n_permanent=1, burn=50)
(spec_match = isapprox(ar2.spectrum, spec_check; atol=1e-12),
 mf_withheld = length(mf.withheld),
 qfm_r_median_vs_tail = (qfm.true_r(0.5), qfm.true_r(0.1)),
 gdfm_irf_shape = size(gdfm.irf_true))
```

### Microeconometric, Causal, Local Projection & GMM DGPs

Microeconometric and causal simulators return clean matrices or `DataFrame`s with planted structural parameters and exact identification diagnostics:

```math
y_{it} = \alpha_i + \lambda_t + \tau(g_i, t - g_i)\,\mathbf{1}\{t \ge g_i\} + \delta_{\text{pt}}(t - g_i)\mathbf{1}\{t < g_i\} + \varepsilon_{it},
\qquad
\alpha_i = \bar{x}_i'\xi + u_i
```

where:
- ``\alpha_i`` and ``\lambda_t`` are unit and time fixed effects in `dgp_staggered_did` [callaway_santanna2021](@cite) and `dgp_panel` [mundlak1978](@cite)
- ``\tau(g_i, e)`` is the cohort- and event-time-specific treatment effect for adoption cohort ``g_i`` at event time ``e = t - g_i`` (`0` for never-treated units), and ``\delta_{\text{pt}}`` (`violate_pt`) injects a controlled pre-trend violation
- ``\xi`` (`corr_alpha_x`) scales Mundlak correlated random effects in `dgp_panel` (setting `dynamic_rho > 0` adds a Nickell-biased lagged dependent variable)

`dgp_cross_section` supports 15 microeconometric designs (`:ols`, `:hc`, `:cluster`, `:iv`, `:logit`, `:probit`, `:ordered`, `:mlogit`, `:poisson`, `:nb`, `:tobit`, `:truncreg`, `:heckman`, `:qreg`, `:rdd` [heckman1979](@cite), [tobin1958](@cite), [koenker_bassett1978](@cite)). Local projection and GMM helpers cover `dgp_lp_iv` [jorda2005](@cite), [stock_watson2018](@cite), `dgp_state_dependent_var` [auerbach_gorodnichenko2012](@cite), `dgp_propensity` [angrist_jorda_kuersteiner2018](@cite), `dgp_hac` [newey_west1987](@cite), `dgp_gmm` [hansen1982](@cite), `dgp_pce_draws`, and `dgp_dsge_observed`:

```@example sim_dgp
cs_log = dgp_cross_section(rng; kind=:logit, beta=[0.2, 0.8, -0.5], N=400)
pan = dgp_panel(rng; N=40, T=10, corr_alpha_x=0.6)
pd_pan = xtset(pan.df, :id, :time)
gmm_d = dgp_gmm(rng; kind=:iv, N=300, overid_k=2, invalid_k=0)
report(panel_summary(pd_pan))
```

```@example sim_dgp
(logit_ame = round.(true_logit_ame(cs_log.X, cs_log.beta); digits=4),
 gmm_instruments = size(gmm_d.Z, 2),
 panel_mundlak = pan.mundlak)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding positional `rng` via `Random.Xoshiro(seed)` (universal across all `dgp_*`) |
| `T` | `Int` | `500` (`dgp_var`/`dgp_arima`), `400` (`dgp_ssvarma`/`dgp_vecm`/`dgp_dynamic_factors`), `200` (`dgp_quantile_factors`/`dgp_infinite_gdfm`) | Post-burn-in time-series sample length |
| `burn` | `Int` | `200` (dynamic macro), `100` (`dgp_qfavar`/`dgp_infinite_gdfm`/`dgp_regime_switching`), `500` (`dgp_garch_family`), `50` (`dgp_panel_var`/`dgp_pmg`) | Burn-in periods discarded before returning stationary draws |
| `N` | `Int` | `1000` (`dgp_cross_section`/`dgp_gmm`), `200` (`dgp_panel`), `300` (`dgp_staggered_did`), `40`–`80` (factors) | Cross-sectional sample size or number of panel entities/series |
| `kind` | `Symbol` | Family-specific (`:garch`, `:ccc`, `:markov`, `:ms`, `:ols`, `:iv`, `:linear`, `:adf`, `:expalmon`) | Sub-model variant selector within multi-kind simulators |
| `dist` | `Symbol` | `:student_t` (`dgp_nongaussian_var`/`dgp_ssvarma`), `:normal` (`dgp_garch_family`) | Standardized shock distribution (`:normal`, `:student_t`, `:laplace`, `:mixture`, `:skew`, `:skew_normal`, `:ged`) |
| `nu` | `Real` | `5.0` (SVAR/SVARMA), `8.0` (GARCH), `2.0` (QFM), `4.0` (QFAVAR), `Inf` (SV) | Student-``t`` degrees of freedom (`Inf` for Gaussian where supported) |
| `signal_share` | `Real` | `0.7` (`dgp_dynamic_factors`), `0.75` (`dgp_infinite_gdfm`) | Target population common-component variance share in ``(0, 1]`` |
| `idio_ar` | `Real` | `0.5` (`dgp_dynamic_factors`), `0.0` (`dgp_mixed_frequency_panel`/`dgp_infinite_gdfm`) | Idiosyncratic AR(1) persistence coefficient |
| `a_coef` | `Real` | `0.5` | Maximum rational-filter pole modulus in `dgp_infinite_gdfm` (`|a_coef| < 1`) |
| `n_permanent` | `Int` | `0` | Count of ``I(1)`` permanent common trends in `dgp_infinite_gdfm` (`0 <= n_permanent <= q`) |
| `tail_amplification` | `Real` | `1.5` | Lower-tail lag-1 transmission multiplier in `dgp_qfavar` |
| `ragged` | `Int` | `0` | Trailing monthly periods blanked as `NaN` in `dgp_mixed_frequency_panel` |
| `ragged_target` | `Bool` | `false` | Also blank the final quarterly release when `ragged > 0` |
| `overid_k` | `Int` | `2` | Number of excluded instruments in `dgp_cross_section(; kind=:iv)` and `dgp_gmm` |
| `invalid_k` | `Int` | `0` | Number of endogenous (invalid) instruments for overidentification power tests |
| `corr_alpha_x` | `Float64` | `0.0` | Mundlak fixed-effect correlation loading ``\xi`` in `dgp_panel` (`0.0` = random effects) |
| `dynamic_rho` | `Float64` | `0.0` | Lagged dependent variable coefficient in `dgp_panel` (Nickell-bias arm when ``> 0``) |
| `never_treated_share` | `Float64` | `0.3` | Expected fraction of never-treated units (`cohort = 0`) in `dgp_staggered_did` |
| `violate_pt` | `Float64` | `0.0` | Pre-treatment linear trend slope injected for pre-trend test power in `dgp_staggered_did` |
| `spurious` | `Bool` | `false` | Generate independent non-cointegrated random walks in `dgp_cointreg` when `true` |
| `homogeneous` | `Bool` | `true` | Enforce common long-run slope across panel groups in `dgp_pmg` (`false` for Hausman power) |

## Stored Results

| Family / Function | Returned `NamedTuple` Fields |
|---|---|
| `dgp_var` / `dgp_nongaussian_var` | `(Y, eps, A, Sigma, B0, c)` / `(Y, eps, A, Sigma, B0, dist)` |
| `dgp_heteroskedastic_var` / `dgp_ssvarma` | `(Y, eps, scales, B0, Sigma_full, Lambda, path, kind)` / `(Y, eta, shocks, mu, Phi, Theta, C, p, q, ma_eigenvalues, regime)` |
| `dgp_vecm` / `dgp_cointreg` / `dgp_panel_var` | `(Y, alpha, beta, Gamma, mu, Sigma, eps)` / `(y, X, beta, u)` / `(Y, id, time, A1, mu, Sigma)` |
| `dgp_ardl` / `dgp_nardl` / `dgp_pmg` | `(y, x, phi, beta, theta)` / `(y, x, xp, xn, phi, theta_pos, theta_neg)` / `(Y, X, id, theta, theta_i, phi_i)` |
| `dgp_arima` / `dgp_trend_cycle` / `dgp_ar2_peak` | `(y, phi, theta, d, Phi, Theta, s, c, sigma)` / `(y, trend, cycle, phi)` / `(y, phi, freqs, spectrum)` |
| `dgp_lagged_pair` / `dgp_state_space` / `dgp_unit_root_pair` | `(x, y, d, gain)` / `(y, x, Z, H, T, Q, d, c)` / `(h0, h1, truth)` |
| `dgp_garch_family` / `dgp_sv` / `dgp_mgarch` / `dgp_midas` | `(y, h, eps)` / `(y, h)` / `(Y, H, R)` / `(y, x_hf, w_true, beta)` |
| `dgp_dynamic_factors` / `dgp_mixed_frequency_panel` | `(X, F, Lambda, A, Sigma_F, idio_var, eps, r, p)` / `(Y, is_quarterly, F, Lambda_M, Lambda_Q, A, agg_weights, withheld)` |
| `dgp_quantile_factors` / `dgp_qfavar` / `dgp_infinite_gdfm` | `(X, F_loc, F_scale, F_asym, ..., true_factors, true_loadings, true_r)` / `(X_panel, Y_key, true_factors, A0, true_B, true_qirf, ...)` / `(X, common, idiosyncratic, innovations, irf_true, spectral_density, frequencies, alpha, b, ...)` |
| `dgp_lp_iv` / `dgp_state_dependent_var` / `dgp_propensity` / `dgp_hac` | `(Y, Z, pi1, theta)` / `(Y, G, z, A_exp, A_rec, B0, irf_exp, irf_rec)` / `(Y, D, X, tau, beta_ps, att, ps)` / `(X, u, rho, lrv)` |
| `dgp_cross_section` / `dgp_panel` / `dgp_staggered_did` | `(y, X, beta, ...)` + kind-specific truth (`clust`, `Z`, `ame`, `cutpoints`, `selected`, `cutoff`, `tau`) / `(df, beta, sigma_u, sigma_e, alpha, mundlak, rho_ar, dynamic_rho)` / `(df, att_by_event_time, att_by_cohort, overall_att, cohort_of)` |
| `dgp_regime_switching` / `dgp_gmm` / `dgp_pce_draws` / `dgp_dsge_observed` | `(y, s\|regime\|G, ...)` / `(y, X, Z, beta, pi1)` / `(draws, point, sd)` / `(y_obs, H)` |
| `true_*` helpers | `Matrix` (`true_lyapunov_gamma0`, `true_mm_aggregate`), `Array{Float64,3}` (`true_var_irf`, `true_var_fevd`, `true_var_hd`), `Vector{Float64}` (`true_arma_spectrum`, `true_logit_ame`, `true_probit_ame`) |

## Methods & Formulas

### Reproducible `Xoshiro` Seeding & Closed-Form Population Truths

Every simulator resolves randomness via `_resolve_repro_rng(rng, seed)`: passing an explicit `rng = Xoshiro(s)` threads local RNG state without touching Julia's global stream, while passing `seed::Integer` constructs a fresh `Xoshiro(seed)` overriding `rng`. Analytic helpers compute closed-form population targets directly from structural parameters:

```math
\operatorname{vec}(\Gamma_0) = \bigl(I_{n^2} - A \otimes A\bigr)^{-1}\operatorname{vec}(\Sigma),
\qquad
\Theta_h = \Phi_h B_0,
\qquad
S(\omega) = \frac{\sigma^2}{2\pi}\,\frac{\bigl|1 + \sum_{j=1}^q \theta_j e^{-ij\omega}\bigr|^2}{\bigl|1 - \sum_{k=1}^p \phi_k e^{-ik\omega}\bigr|^2}
```

where:
- ``\Gamma_0`` (`true_lyapunov_gamma0`) is the stationary unconditional covariance of a stable VAR(1)
- ``\Theta_h`` (`true_var_irf`) are the structural MA(``\infty``) impulse response matrices at horizons ``h = 0, \dots, H``, whose cumulative squared entries normalize to `true_var_fevd` and convolve with `eps` in `true_var_hd`
- ``S(\omega)`` (`true_arma_spectrum`) is the exact ARMA(``p, q``) power spectral density evaluated on angular frequency grid ``\omega \in [0, \pi]``

### Parameter Validation & `DataValidationError` Diagnostics

Simulators fail fast with `ArgumentError` on malformed parameter specifications (passing both `B0` and `Sigma` to `dgp_var`, unknown `kind` or `dist` tokens, `T < 1`, `nu <= 2` in `dgp_ssvarma`, unstable `|a_coef| >= 1` in `dgp_infinite_gdfm`, or `tau ∉ (0, 1)` in `true_r` / `true_qirf`). When simulated outputs are wrapped in `TimeSeriesData`, `PanelData`, or `CrossSectionData` containers, structural checks (`apply_tcode`, `validate_for_model`, `xtset`) raise `DataValidationError` whenever a simulated sample violates positivity, dimensionality, or panel uniqueness contracts:

```@example sim_dgp
err_arg = try
    dgp_var(rng; B0=Matrix(1.0I, 3, 3), Sigma=Matrix(1.0I, 3, 3))
    nothing
catch e
    typeof(e)
end
err_val = try
    validate_for_model(TimeSeriesData(dgp_var(rng; T=40).Y), :arima)
    nothing
catch e
    typeof(e)
end
(both_B0_Sigma_error = err_arg, container_validation_error = err_val)
```

## References

- [angrist_jorda_kuersteiner2018](@cite)
- [auerbach_gorodnichenko2012](@cite)
- [bai_ng2002](@cite)
- [baillie_bollerslev_mikkelsen1996](@cite)
- [barigozzi_lippi_luciani2021](@cite)
- [bollerslev1986](@cite)
- [box_jenkins1970](@cite)
- [callaway_santanna2021](@cite)
- [chen_dolado_gonzalo2021](@cite)
- [ding_granger_engle1993](@cite)
- [durbin_koopman2012](@cite)
- [engle1982](@cite)
- [engle2002dcc](@cite)
- [engle_kroner1995](@cite)
- [forni_hallin_lippi_zaffaroni2015](@cite)
- [ghysels2007](@cite)
- [glosten_jagannathan_runkle1993](@cite)
- [gourieroux_monfort_renne2020](@cite)
- [hamilton1989](@cite)
- [hansen1982](@cite)
- [heckman1979](@cite)
- [johansen1991](@cite)
- [jorda2005](@cite)
- [kilian_lutkepohl2017](@cite)
- [kim_shephard_chib1998](@cite)
- [koenker_bassett1978](@cite)
- [korobilis_schroder2025](@cite)
- [lutkepohl2005](@cite)
- [mundlak1978](@cite)
- [nelson1991](@cite)
- [newey_west1987](@cite)
- [pesaran_shin_smith1999](@cite)
- [pesaran_shin_smith2001](@cite)
- [phillips_hansen1990](@cite)
- [shin_yu_greenwood_nimmo2014](@cite)
- [stock_watson1993](@cite)
- [stock_watson2018](@cite)
- [terasvirta1994](@cite)
- [tobin1958](@cite)
- [tong1990](@cite)

**See also:** [Data Containers & Tables Interop](@ref data_containers), [Bundled Datasets & Transformations](@ref datasets_transforms), [VAR & Bayesian VAR](@ref var_bvar), [Statistical & Non-Gaussian Identification](@ref statistical_identification), [Factor Models & FAVAR](@ref factor_favar), [Volatility Models](@ref volatility), [Panel Models](@ref panel_models), [Causal Inference & DiD](@ref causal_inference), [API Reference](@ref api_page).

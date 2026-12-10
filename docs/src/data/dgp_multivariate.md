# [Multivariate System Generators](@id dgp_multivariate)

The multivariate simulation suite generates ground-truth dynamic macro systems across Gaussian, non-Gaussian, and heteroskedastic VAR/SVAR ([`dgp_var`](@ref), [`dgp_nongaussian_var`](@ref), [`dgp_heteroskedastic_var`](@ref)), non-fundamental SVARMA ([`dgp_ssvarma`](@ref)), cointegrated VECM, Panel VAR, ARDL, NARDL, and PMG ([`dgp_vecm`](@ref), [`dgp_cointreg`](@ref), [`dgp_panel_var`](@ref), [`dgp_ardl`](@ref), [`dgp_nardl`](@ref), [`dgp_pmg`](@ref)), dynamic, mixed-frequency, quantile, and infinite-dimensional factor panels ([`dgp_dynamic_factors`](@ref), [`dgp_mixed_frequency_panel`](@ref), [`dgp_quantile_factors`](@ref), [`dgp_qfavar`](@ref), [`dgp_infinite_gdfm`](@ref)), multivariate GARCH ([`dgp_mgarch`](@ref)), local projections ([`dgp_lp_iv`](@ref), [`dgp_state_dependent_var`](@ref)), and structural observables ([`dgp_pce_draws`](@ref), [`dgp_dsge_observed`](@ref)), paired with closed-form `true_*` population moments.

```@setup dgp_mv
using MacroEconometricModels, Random
rng = Xoshiro(2026)
```

## Syntax

```julia
# VAR, structural SVAR, non-fundamental SVARMA, and analytic truth helpers
dgp_var(rng; A, B0=nothing, Sigma=nothing, c=nothing, T=500, burn=200, seed=nothing)
dgp_nongaussian_var(rng; A, B0, dist=:student_t, nu=5.0, T=1000, burn=200, seed=nothing)
dgp_heteroskedastic_var(rng; A, B0, kind=:markov, Lambda, T=1000, burn=200, seed=nothing)
dgp_ssvarma(rng; T=400, mu=nothing, Phi=nothing, Theta=nothing, C=nothing,
            dist=:student_t, nu=5.0, skew=0.0, burn=200, tol=1e-8, seed=nothing)
true_lyapunov_gamma0(A, Sigma);  true_var_irf(A, B0, H)
true_var_fevd(A, B0, H);         true_var_hd(A, B0, eps; c=nothing)

# Cointegration, ARDL, NARDL, Panel VAR, and PMG
dgp_vecm(rng; alpha, beta, Gamma, mu=nothing, Sigma=nothing, T=400, burn=200, seed=nothing)
dgp_cointreg(rng; beta=[2.0, -1.0], T=500, endog_rho=0.7, sigma_u=1.0, spurious=false, seed=nothing)
dgp_panel_var(rng; A1, N=30, T=25, mu_sd=1.0, Sigma=nothing, burn=50, seed=nothing)
dgp_ardl(rng; phi=0.6, beta0=0.8, beta1=0.4, rho_x=0.7, c=0.5, T=300, burn=100, seed=nothing)
dgp_nardl(rng; phi=0.6, beta_pos=0.9, beta_neg=0.3, rho_x=0.7, T=300, burn=100, seed=nothing)
dgp_pmg(rng; theta=1.5, N=20, T=50, homogeneous=true, burn=50, seed=nothing)

# Factor panels, mixed-frequency nowcasting, MGARCH, LP, and DSGE observables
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
dgp_mgarch(rng; kind=:ccc, n_vars=2, T=1000, R, a=0.05, b=0.9, burn=200, seed=nothing)
dgp_lp_iv(rng; T=400, pi1=1.5, theta=1.0, seed=nothing)
dgp_state_dependent_var(rng; A_exp, A_rec, B0, gamma=3.0, T=2000, burn=200, H=12, seed=nothing)
dgp_pce_draws(rng, ce_point; sd=0.1, corr=0.0, n_draws=500, seed=nothing)
dgp_dsge_observed(rng, y_clean; H=nothing, trends=nothing, seed=nothing)
```

## Quick Start

Simulate a 3-variable stationary VAR(1) via `dgp_var`, wrap the output in `TimeSeriesData`, estimate the VAR, and inspect the recovered parameters and Cholesky impulse responses (which benchmark against `true_var_irf(sim_v.A, sim_v.B0, 8)`):

```@example dgp_mv
sim_v = dgp_var(rng; T=400, burn=200)
ts_v  = TimeSeriesData(sim_v.Y; varnames=["y1", "y2", "y3"], frequency=Quarterly)
fit_v = estimate_var(ts_v, 1)
report(fit_v)
```

```@example dgp_mv
ir_v = irf(fit_v, 8; method=:cholesky, ci_method=:none)
report(ir_v)
```

## Model Specification

Multivariate macro simulators share the structural VARMA, vector error-correction, and large-panel factor representations [lutkepohl2005](@cite), [kilian_lutkepohl2017](@cite), [gourieroux_monfort_renne2020](@cite), [johansen1991](@cite):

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
- ``B_0`` (or ``C`` in `dgp_ssvarma`) is the ``n \times n`` structural impact matrix with reduced-form covariance ``\Sigma = B_0 B_0'``
- ``\Lambda_t`` is the diagonal time-varying shock variance matrix in `dgp_heteroskedastic_var` (`:markov`, `:garch`, `:smooth`, `:external`; ``\Lambda_t = I_n`` otherwise)
- ``\eta_t`` are mutually and serially independent unit-variance shocks (Gaussian in `dgp_var`; `:student_t`, `:laplace`, `:mixture`, `:skew`, `:skew_normal`, `:ged` in `dgp_nongaussian_var` and `dgp_ssvarma`)
- ``\alpha, \beta \in \mathbb{R}^{n \times r}`` are the VECM adjustment and cointegrating matrices in `dgp_vecm`

High-dimensional panel generators produce dynamic factors (`dgp_dynamic_factors` [bai_ng2002](@cite)), Mariano–Murasawa mixed-frequency ragged-edge panels (`dgp_mixed_frequency_panel`), Chen–Dolado–Gonzalo quantile factor panels where scale factors vanish at ``\tau = 0.5`` and activate in the tails (`dgp_quantile_factors` [chen_dolado_gonzalo2021](@cite)), tail-amplifying QFAVAR systems (`dgp_qfavar` [korobilis_schroder2025](@cite)), and infinite-dimensional rational-filter GDFMs with optional ``I(1)`` common trends (`dgp_infinite_gdfm` [forni_hallin_lippi_zaffaroni2015](@cite), [barigozzi_lippi_luciani2021](@cite)).

## Empirical Usage

### Non-Gaussian Structural Systems

Because Gaussian white noise leaves orthogonal rotations unidentified, `dgp_nongaussian_var` simulates standardized heavy-tailed or asymmetric shocks so statistical SVAR estimators such as FastICA recover the true impact matrix ``B_0`` up to permutation and sign:

```@example dgp_mv
ng_sim = dgp_nongaussian_var(rng; dist=:laplace, T=500, burn=200)
ng_var = estimate_var(ng_sim.Y, 1; varnames=["y1", "y2", "y3"])
ng_ica = identify_fastica(ng_var; rng=rng)
report(ng_ica)
```

### Cointegrated Systems

`dgp_vecm` defaults to a three-variable rank-1 cointegrated system with distinct adjustment speeds and short-run dynamics, allowing direct verification of Johansen rank tests [johansen1991](@cite) alongside `dgp_cointreg` [phillips_hansen1990](@cite), `dgp_ardl` [pesaran_shin_smith2001](@cite), `dgp_nardl` [shin_yu_greenwood_nimmo2014](@cite), and `dgp_pmg` [pesaran_shin_smith1999](@cite):

```@example dgp_mv
vc_sim = dgp_vecm(rng; T=350, burn=200)
report(test_johansen(vc_sim.Y, 2))
```

### Dynamic Factor Panels

`dgp_dynamic_factors` scales factor loadings via the companion Lyapunov equation so the population common-component variance share equals `signal_share` exactly [bai_ng2002](@cite):

```@example dgp_mv
fac_sim = dgp_dynamic_factors(rng; r=2, p=1, N=30, T=200, signal_share=0.7, burn=100)
fac_fit = estimate_factors(fac_sim.X, 2)
report(fac_fit)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding positional `rng` via `Xoshiro(seed)` |
| `T` | `Int` | `500` (`dgp_var`/`dgp_cointreg`), `1000` (`dgp_nongaussian_var`/`dgp_heteroskedastic_var`/`dgp_mgarch`), `400` (`dgp_ssvarma`/`dgp_vecm`/`dgp_dynamic_factors`/`dgp_lp_iv`), `200` (`dgp_quantile_factors`/`dgp_infinite_gdfm`) | Retained post-burn-in time-series length |
| `burn` | `Int` | `200` (VAR/SVAR/SVARMA/VECM/DFM/MGARCH), `100` (`dgp_ardl`/`dgp_nardl`/`dgp_qfavar`/`dgp_infinite_gdfm`), `50` (`dgp_panel_var`/`dgp_pmg`) | Burn-in periods discarded before returning stationary draws |
| `dist` | `Symbol` | `:student_t` | Shock distribution in `dgp_nongaussian_var` and `dgp_ssvarma` |
| `nu` | `Real` | `5.0` (SVAR/SVARMA), `2.0` (QFM), `4.0` (QFAVAR) | Student-``t`` degrees of freedom |
| `signal_share` | `Real` | `0.7` (`dgp_dynamic_factors`), `0.75` (`dgp_infinite_gdfm`) | Population common-component variance share in ``(0, 1]`` |
| `idio_ar` | `Real` | `0.5` (`dgp_dynamic_factors`), `0.0` (`dgp_mixed_frequency_panel`/`dgp_infinite_gdfm`) | Idiosyncratic AR(1) persistence |
| `a_coef` | `Real` | `0.5` | Maximum rational-filter pole magnitude in `dgp_infinite_gdfm` (`|a_coef| < 1`) |
| `n_permanent` | `Int` | `0` | Count of ``I(1)`` permanent trends in `dgp_infinite_gdfm` |
| `tail_amplification` | `Real` | `1.5` | Lower-tail lag-1 multiplier in `dgp_qfavar` |
| `ragged` | `Int` | `0` | Trailing monthly periods blanked as `NaN` in `dgp_mixed_frequency_panel` |
| `ragged_target` | `Bool` | `false` | Also withhold trailing quarterly releases when `ragged > 0` |
| `spurious` | `Bool` | `false` | Draw independent non-cointegrated random walks in `dgp_cointreg` |
| `homogeneous` | `Bool` | `true` | Enforce common long-run slope across entities in `dgp_pmg` |

## Stored Results

| Generator / Helper | Returned Fields |
|---|---|
| `dgp_var` / `dgp_nongaussian_var` | `(Y, eps, A, Sigma, B0, c)` / `(Y, eps, A, Sigma, B0, dist)` |
| `dgp_heteroskedastic_var` / `dgp_ssvarma` | `(Y, eps, scales, B0, Sigma_full, Lambda, path, kind)` / `(Y, eta, shocks, mu, Phi, Theta, C, p, q, ma_eigenvalues, regime)` |
| `dgp_vecm` / `dgp_cointreg` / `dgp_panel_var` | `(Y, alpha, beta, Gamma, mu, Sigma, eps)` / `(y, X, beta, u)` / `(Y, id, time, A1, mu, Sigma)` |
| `dgp_ardl` / `dgp_nardl` / `dgp_pmg` | `(y, x, phi, beta, theta)` / `(y, x, xp, xn, phi, theta_pos, theta_neg)` / `(Y, X, id, theta, theta_i, phi_i)` |
| `dgp_dynamic_factors` / `dgp_mixed_frequency_panel` | `(X, F, Lambda, A, Sigma_F, idio_var, eps, r, p)` / `(Y, is_quarterly, F, Lambda_M, Lambda_Q, A, agg_weights, withheld)` |
| `dgp_quantile_factors` / `dgp_qfavar` / `dgp_infinite_gdfm` | `(X, F_loc, F_scale, ..., true_factors, true_loadings, true_r)` / `(X_panel, Y_key, true_factors, A0, true_B, true_qirf, ...)` / `(X, common, idiosyncratic, innovations, irf_true, spectral_density, frequencies, ...)` |
| `dgp_mgarch` / `dgp_lp_iv` / `dgp_state_dependent_var` | `(Y, H, R)` / `(Y, Z, pi1, theta)` / `(Y, G, z, A_exp, A_rec, B0, irf_exp, irf_rec)` |
| `dgp_pce_draws` / `dgp_dsge_observed` | `(draws, point, sd)` / `(y_obs, H)` |
| `true_lyapunov_gamma0` / `true_var_irf` / `true_var_fevd` / `true_var_hd` / `true_mm_aggregate` | Exact population `Matrix{Float64}` or `Array{Float64,3}` benchmarks |

## Methodology

### Closed-Form Population Truths

The paired `true_*` helpers compute exact analytical population targets directly from structural parameters [lutkepohl2005](@cite), [engle2002dcc](@cite), [jorda2005](@cite):

```math
\operatorname{vec}(\Gamma_0) = \bigl(I_{n^2} - A \otimes A\bigr)^{-1}\operatorname{vec}(\Sigma),
\qquad
\Theta_h = \Phi_h B_0,
\qquad
\omega_{ij}(H) = \frac{\sum_{h=0}^{H} \Theta_{h, ij}^2}{\sum_{k=1}^{n}\sum_{h=0}^{H} \Theta_{h, ik}^2}
```

where:
- ``\Gamma_0`` (`true_lyapunov_gamma0`) is the stationary unconditional covariance of a stable companion VAR(1)
- ``\Theta_h`` (`true_var_irf`) are the structural MA(``\infty``) impulse response matrices at horizons ``h = 0, \dots, H``
- ``\omega_{ij}(H)`` (`true_var_fevd`) are horizon-``H`` forecast error variance shares summing to `1` across every row ``i``

### Error Diagnostics

- `ArgumentError`: raised when passing both `B0` and `Sigma` to `dgp_var`; on unrecognized `dist` or `kind` tokens; when `T < 1`, `burn < 0`, `|a_coef| >= 1`, `n_permanent > q`, `nu <= 0`, or `signal_share ∉ (0, 1]`; or when calling `true_r`/`true_factors` with `tau ∉ (0, 1)`.
- `PosDefException`: raised if user-provided `Sigma`, `Sigma_F`, or `R` matrices fail Cholesky positive-definiteness.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Data Generators](@ref dgp_time_series), [Cross-Sectional Causal Generators](@ref dgp_cross_sectional), [Reduced-Form Vector Autoregression](@ref var), [Non-Gaussian SVAR](@ref svar_nongaussian), [Vector Error Correction Models](@ref vecm), [Static Factor Models](@ref static_factors), [Data Architecture API](@ref api_data).

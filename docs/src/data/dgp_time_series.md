# [Time Series Data Generators](@id dgp_time_series)

The univariate time-series simulation suite generates reproducible ground-truth samples across ARIMA and seasonal SARIMA ([`dgp_arima`](@ref)), trend-cycle decompositions ([`dgp_trend_cycle`](@ref)), spectral peaks and lagged transfer pairs ([`dgp_ar2_peak`](@ref), [`dgp_lagged_pair`](@ref), [`true_arma_spectrum`](@ref)), linear state-space models ([`dgp_state_space`](@ref)), unit-root hypothesis-test pairs ([`dgp_unit_root_pair`](@ref)), conditional and stochastic volatility ([`dgp_garch_family`](@ref), [`dgp_sv`](@ref)), MIDAS regressions ([`dgp_midas`](@ref)), and regime-switching processes ([`dgp_regime_switching`](@ref)). Every generator takes an explicit `rng::AbstractRNG` (or integer `seed`), discards stationary burn-in draws, and returns exact population parameters and latent paths.

```@setup dgp_ts
using MacroEconometricModels, Random
rng = Xoshiro(2026)
```

## Syntax

```julia
# Univariate ARIMA, trend-cycle, spectral, state-space, and test pairs
dgp_arima(rng; phi=Float64[], theta=Float64[], d=0, Phi=Float64[], Theta=Float64[],
          s=0, c=0.0, sigma=1.0, T=500, burn=200, seed=nothing)
dgp_trend_cycle(rng; trend=:rw, drift=0.1, period=16.0, rho=0.9, sigma_trend=0.3,
                sigma_cycle=1.0, sigma_noise=0.2, T=400, seed=nothing)
dgp_ar2_peak(rng; period=8.0, modulus=0.9, sigma=1.0, T=1000, burn=200, seed=nothing)
dgp_lagged_pair(rng; d=3, gain=2.0, T=1000, burn=200, seed=nothing)
dgp_state_space(rng; Z=[1.0;;], H=[0.5;;], T_mat=[0.9;;], Q=[0.5;;],
                d=nothing, c=nothing, a1=nothing, T=300, seed=nothing)
dgp_unit_root_pair(rng; kind=:adf, T=200, phi=0.5, break_at=0.5, deterministic=:constant,
                   rho=0.9, N=20, csd=false, seed=nothing)
true_arma_spectrum(phi, theta, sigma, freqs)

# Volatility, MIDAS, and regime switching
dgp_garch_family(rng; kind=:garch, omega=0.02, alpha=0.08, beta=0.88, gamma=0.06,
                 delta=1.5, d=0.4, theta=-0.05, mu=0.0, dist=:normal, nu=8.0,
                 T=3000, burn=500, seed=nothing)
dgp_sv(rng; mu=-0.5, phi=0.95, sigma_eta=0.2, rho_lev=0.0, nu=Inf,
       T=1500, burn=200, seed=nothing)
dgp_midas(rng; m=3, K=12, T=200, theta=[-0.5], kind=:expalmon, beta=1.0, rho=0.5,
          sigma=0.5, seed=nothing)
dgp_regime_switching(rng; kind=:ms, T=600, burn=100, mu=(-1.0, 3.0), phi=0.4,
                     sigma=0.6, P=[0.9 0.1; 0.15 0.85], seed=nothing)
```

## Quick Start

Simulate a stationary ARMA(1, 1) process (`phi = [0.65]`, `theta = [0.30]`, `sigma = 1.0`) with reproducible `Xoshiro` seeding and verify parameter recovery via `estimate_arma`:

```@example dgp_ts
sim_arma = dgp_arima(rng; phi=[0.65], theta=[0.30], sigma=1.0, T=400, burn=200)
fit_arma = estimate_arma(sim_arma.y, 1, 1)
report(fit_arma)
```

## Model Specification

Univariate dynamic generators span Box–Jenkins ARMA/ARIMA [box_jenkins1970](@cite), Durbin–Koopman linear Gaussian state-space forms [durbin_koopman2012](@cite), conditional heteroskedasticity [bollerslev1986](@cite), stochastic volatility [kim_shephard_chib1998](@cite), MIDAS lag polynomials [ghysels2007](@cite), and regime-switching transitions [hamilton1989](@cite), [terasvirta1994](@cite):

```math
y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \varepsilon_t + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j},
\qquad
\varepsilon_t = \sqrt{h_t}\, z_t,
\qquad
S(\omega) = \frac{\sigma^2}{2\pi}\,\frac{\bigl|1 + \sum_{j=1}^q \theta_j e^{-ij\omega}\bigr|^2}{\bigl|1 - \sum_{i=1}^p \phi_i e^{-ij\omega}\bigr|^2}
```

where:
- ``\phi_i`` and ``\theta_j`` are the non-seasonal AR and MA coefficients (extended by seasonal lags ``s`` and integration order ``d`` in `dgp_arima`)
- ``h_t`` is the latent conditional variance path returned alongside `y` in `dgp_garch_family` (9 families: `:arch`, `:garch`, `:egarch`, `:gjr`, `:aparch`, `:igarch`, `:cgarch`, `:figarch`, `:fiegarch`) and `dgp_sv` (``h_t = \exp(\text{log-vol}_t)``)
- ``z_t`` are unit-variance standardized innovations (`:normal`, `:student_t`, or `:laplace`)
- ``S(\omega)`` (`true_arma_spectrum`) is the exact population power spectral density on angular frequency grid ``\omega \in [0, \pi]``

## Empirical Usage

### Volatility Path Simulation

`dgp_garch_family` returns both the return series `y` and the exact latent conditional-variance trajectory `h` after discarding `burn` initialization periods. Below we generate a persistent GARCH(1, 1) series with known parameters (`omega = 0.05`, `alpha = 0.10`, `beta = 0.82`) and verify MLE recovery:

```@example dgp_ts
g_sim = dgp_garch_family(rng; kind=:garch, omega=0.05, alpha=0.10, beta=0.82, T=1000, burn=200)
g_fit = estimate_garch(g_sim.y, 1, 1)
report(g_fit)
```

### Regime-Switching Simulation

`dgp_regime_switching` generates two-state Markov-switching AR (`:ms` [hamilton1989](@cite)), self-exciting threshold AR (`:setar` [tong1990](@cite)), and logistic/exponential smooth-transition AR (`:lstar`, `:estr` [terasvirta1994](@cite)) series paired with the exact latent state or transition weight vector:

```@example dgp_ts
ms_sim = dgp_regime_switching(rng; kind=:ms, T=300, burn=100,
                              mu=(-1.5, 2.5), phi=0.4, sigma=0.6,
                              P=[0.92 0.08; 0.12 0.88])
ms_fit = estimate_ms_ar(ms_sim.y, 1; k_regimes=2)
report(ms_fit)
```

### Hypothesis-Test Benchmark Pairs

`dgp_unit_root_pair` produces matched null (`h0`) and alternative (`h1`) series across 13 test families (`:adf`, `:kpss`, `:trend`, `:break_level`, `:break_trend`, `:seasonal`, `:fourier`, `:explosive`, `:cointegrated_pair`, `:granger`, `:panel_ur`, `:nongaussian`, `:heteroskedastic_groups`) for size and power verification:

```@example dgp_ts
ur_pair = dgp_unit_root_pair(rng; kind=:adf, T=250, phi=0.6, deterministic=:constant)
report(test_adf(ur_pair.h0; trend=:constant))
```

```@example dgp_ts
report(test_adf(ur_pair.h1; trend=:constant))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `seed` | `Union{Integer,Nothing}` | `nothing` | Optional integer seed overriding positional `rng` via `Xoshiro(seed)` |
| `T` | `Int` | `500` (`dgp_arima`), `400` (`dgp_trend_cycle`), `1000` (`dgp_ar2_peak`/`dgp_lagged_pair`), `300` (`dgp_state_space`), `3000` (`dgp_garch_family`), `1500` (`dgp_sv`), `200` (`dgp_midas`/`dgp_unit_root_pair`), `600` (`dgp_regime_switching`) | Retained sample length after burn-in |
| `burn` | `Int` | `200` (`dgp_arima`/`dgp_ar2_peak`/`dgp_lagged_pair`/`dgp_sv`), `500` (`dgp_garch_family`), `100` (`dgp_regime_switching`) | Burn-in draws discarded prior to returning stationary samples |
| `kind` | `Symbol` | `:garch` (`dgp_garch_family`), `:ms` (`dgp_regime_switching`), `:expalmon` (`dgp_midas`), `:adf` (`dgp_unit_root_pair`) | Sub-model variant selector |
| `dist` | `Symbol` | `:normal` | Standardized shock distribution in `dgp_garch_family` (`:normal`, `:student_t`, `:laplace`) |
| `nu` | `Real` | `8.0` (`dgp_garch_family`), `Inf` (`dgp_sv`) | Student-``t`` degrees of freedom (`Inf` for Gaussian in `dgp_sv`) |
| `rho_lev` | `Float64` | `0.0` | Return-volatility leverage correlation in `dgp_sv` |
| `deterministic` | `Symbol` | `:constant` | Deterministic component in `dgp_unit_root_pair` (`:none`, `:constant`, `:trend`) |

## Stored Results

| Generator | Returned Fields (`NamedTuple`) |
|---|---|
| `dgp_arima` | `(y, phi, theta, d, Phi, Theta, s, c, sigma)` |
| `dgp_trend_cycle` | `(y, trend, cycle, phi)` |
| `dgp_ar2_peak` | `(y, phi, freqs, spectrum)` |
| `dgp_lagged_pair` | `(x, y, d, gain)` |
| `dgp_state_space` | `(y, x, Z, H, T, Q, d, c)` |
| `dgp_unit_root_pair` | `(h0, h1, truth)` |
| `dgp_garch_family` | `(y, h, eps)` |
| `dgp_sv` | `(y, h)` |
| `dgp_midas` | `(y, x_hf, w_true, beta)` |
| `dgp_regime_switching` | `(y, s\|regime\|G, ...)` plus true regime parameters |
| `true_arma_spectrum` | `Vector{Float64}` exact spectral density on `freqs` |

## Methodology

### Burn-In Stabilization

Every simulator resolves randomness through `_resolve_repro_rng(rng, seed)` without mutating Julia's global RNG stream: supplying `rng = Xoshiro(s)` advances local state deterministically, whereas passing `seed::Integer` instantiates a fresh `Xoshiro(seed)`. Dynamic recursions run for `T + burn` periods from stationary initial conditions (including stationary variance initialization `omega / max(0.05, 1 - alpha - beta)` in GARCH and stationary log-variance mean `omega / (1 - beta)` in EGARCH) and slice `(burn + 1):(T + burn)` so retained draws match the ergodic distribution.

### Error Diagnostics

- `ArgumentError`: thrown on unrecognized `kind`, `dist`, or `trend` symbols across `dgp_trend_cycle`, `dgp_unit_root_pair`, `dgp_garch_family`, `dgp_midas`, and `dgp_regime_switching`.
- `PosDefException`: thrown by `dgp_state_space` if user-supplied covariance matrices `H` or `Q` fail Cholesky positive-definiteness.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Multivariate System Generators](@ref dgp_multivariate), [Cross-Sectional Causal Generators](@ref dgp_cross_sectional), [ARIMA Models](@ref arima), [Standard GARCH Models](@ref arch_garch), [Markov-Switching Autoregression](@ref markov_switching), [Classical Unit Root Tests](@ref classical_unit_root), [Data Architecture API](@ref api_data).

# [Linear Algebra Kernels](@id linear_kalman_kernels)

Hardened matrix factorizations, discrete-time Riccati steady-state filters, and the consolidated parametric Kalman filter and Rauch–Tung–Striebel smoother form the linear-algebra foundation shared across VAR, ARIMA, dynamic factor, nowcasting, and structural DSGE estimators [golub_vanloan2013](@cite), [durbin_koopman2012](@cite). This page documents `robust_inv`, `safe_cholesky`, `safe_cholesky_jitter`, `steady_state_kalman` (`SteadyStateKalman`), and the underlying Joseph-stabilized Kalman filtering and smoothing architecture (`src/math/kalman.jl`, `src/math/kalman_kernel.jl`).

```@setup inf_kalman
using MacroEconometricModels, DataFrames, LinearAlgebra, Random, Statistics
rng = Xoshiro(202621)

# Well-conditioned, rank-deficient PSD, and near-singular matrices for hardened kernels
S_pd  = [2.0 0.6; 0.6 1.5]
S_psd = [1.0 1.0; 1.0 1.0]
A_ill = [1.0 1.0; 1.0 1.0 + 1e-12]

# Empirical Nile river annual flow at Aswan (Durbin and Koopman 2012 benchmark)
nile = load_example(:nile)
ll_nile = estimate_local_level(nile)
```

## Syntax

```julia
# Hardened internal matrix inversion and scale-relative Cholesky factorization (Dual-preserving)
Ainv         = MacroEconometricModels.robust_inv(A; silent=false, rcond_tol=sqrt(eps(T)))
L            = MacroEconometricModels.safe_cholesky(A; rel_jitter=1e-10, silent=false)
L, jitter    = MacroEconometricModels.safe_cholesky_jitter(A; rel_jitter=1e-10, silent=false)

# Steady-state Kalman filter via discrete algebraic Riccati equation (DARE)
ssk          = steady_state_kalman(Z, H, Tt, RQR; G=nothing)

# Empirical state-space entry points backed by the consolidated Kalman kernel
ss_ll        = estimate_local_level(y; init_mode=:kappa, kappa=1e6)
ss_llt       = estimate_local_linear_trend(y; init_mode=:kappa, kappa=1e6)
ss_custom    = estimate_statespace(y, build, θ0; init_mode=:kappa, kappa=1e6,
                                   max_iter=1000, tol=nothing)
```

## Quick Start

Estimate the canonical Durbin–Koopman local-level state-space model on the empirical Nile river dataset (`load_example(:nile)`), backed by the consolidated Joseph-form Kalman kernel:

```@example inf_kalman
report(ll_nile)
```

Compute the steady-state Kalman gain and Riccati covariance from the estimated local-level transition and noise parameters:

```@example inf_kalman
ssk = steady_state_kalman(ll_nile.Z, ll_nile.H, ll_nile.Tt, ll_nile.R * ll_nile.Q * ll_nile.R')
report(ssk)
```

Factor a strictly positive-definite matrix and a rank-1 positive semi-definite covariance matrix via `safe_cholesky_jitter`, and invert a near-singular system safely via `robust_inv`:

```@example inf_kalman
L_pd, j_pd   = MacroEconometricModels.safe_cholesky_jitter(S_pd; silent=true)
L_psd, j_psd = MacroEconometricModels.safe_cholesky_jitter(S_psd; silent=true)
A_pinv       = MacroEconometricModels.robust_inv(A_ill; silent=true)
DataFrame(Operation = ["safe_cholesky_jitter(S_pd)",
                       "safe_cholesky_jitter(S_psd)",
                       "robust_inv(A_ill) Moore-Penrose check"],
          Applied_Jitter = [j_pd, j_psd, 0.0],
          Residual_Norm = [round(norm(L_pd * L_pd' - S_pd); sigdigits=3),
                           round(norm(L_psd * L_psd' - (S_psd + j_psd * I)); sigdigits=3),
                           round(norm(A_ill * A_pinv * A_ill - A_ill); sigdigits=3)])
```

## Model Specification

### Condition-Guarded Inversion and Cholesky Jitter

`robust_inv` computes `inv(A)` and evaluates an ``O(n^2)`` 1-norm condition guard; whenever `A` is singular or its condition number exceeds ``1 / \tau_{\text{rcond}}``, it switches cleanly to an SVD Moore–Penrose pseudo-inverse [golub_vanloan2013](@cite). `safe_cholesky_jitter` attempts exact `cholesky(Hermitian(A))` first and, on failure, escalates a scale-relative diagonal ridge proportional to the mean diagonal across six powers of ten before raising `SingularSystemError`:

```math
\kappa_1(A) = \|A\|_1 \|A^{-1}\|_1 > \frac{1}{\tau_{\text{rcond}}}, \qquad \tilde{A}_k = A + \left(10^k \, \eta_{\text{rel}} \, \frac{\operatorname{tr}(A)}{n}\right) I_n, \quad k \in \{0, 1, \dots, 5\}
```

where:
- ``\kappa_1(A)`` is the 1-norm condition estimate reusing ``A^{-1}`` in ``O(n^2)`` work,
- ``\tau_{\text{rcond}}`` (`rcond_tol`, default ``\sqrt{\varepsilon_T}``) is the reciprocal condition cutoff (`0` disables the near-singularity check in hot loops),
- ``\eta_{\text{rel}}`` (`rel_jitter`, default `1e-10`) scales with mean diagonal ``\operatorname{tr}(A)/n`` (falling back to absolute ``\eta_{\text{rel}}`` when ``\operatorname{tr}(A) \le 0``),
- ``k`` is the smallest integer step in ``0, \dots, 5`` for which ``\tilde{A}_k = L L'`` succeeds.

### Consolidated Joseph Kalman Filter

For the linear-Gaussian state-space system ``\alpha_{t+1} = b + T_t \alpha_t + \eta_t`` (``\operatorname{Cov}(\eta_t) = R Q R'``) and ``y_t = d + Z \alpha_t + \nu_t`` (``\operatorname{Cov}(\nu_t) = H``, optional cross-covariance ``G = \operatorname{Cov}(\eta_t, \nu_t)``), the consolidated kernel (`src/math/kalman_kernel.jl`) computes gains and log-determinants from the same `safe_cholesky` factor of innovation covariance ``F_t = Z P_{t|t-1} Z' + H``, preserves symmetric positive semi-definiteness via the Joseph covariance update, and finds steady-state limits by solving the discrete-time algebraic Riccati equation (DARE) [durbin_koopman2012](@cite), [harvey1989](@cite):

```math
P_{t|t} = (I - K_t Z) P_{t|t-1} (I - K_t Z)' + K_t H K_t', \qquad P_{\infty} = T P_{\infty} T' + R Q R' - (T P_{\infty} Z' + G) F_{\infty}^{-1} (T P_{\infty} Z' + G)'
```

where:
- ``P_{t|t-1}`` and ``P_{t|t}`` are predicted and filtered state error covariances,
- ``K_t = P_{t|t-1} Z' F_t^{-1}`` is the filtered Kalman gain formed via triangular solves on the Cholesky factor of ``F_t``,
- ``P_{\infty}`` (`SteadyStateKalman.P_pred`) is the stabilizing positive semi-definite DARE solution with closed-loop eigenvalues ``\operatorname{eig}(T - K_{\text{dare}} Z)`` strictly inside the unit circle.

## Empirical Usage

### Precision Genericity and Indefinite Rejection

Both `robust_inv` and `safe_cholesky` / `safe_cholesky_jitter` accept arbitrary `Real` tolerances on `Float32`, `Float64`, `BigFloat`, integer, and `ForwardDiff.Dual` matrices—preserving exact automatic-differentiation partial derivatives while rejecting genuinely indefinite matrices with `SingularSystemError`:

```@example inf_kalman
L_f32, j_f32 = MacroEconometricModels.safe_cholesky_jitter(Float32.(S_pd); rel_jitter=1e-10, silent=true)
indef_err = try
    MacroEconometricModels.safe_cholesky([1.0 0.0; 0.0 -5.0]; silent=true)
    nothing
catch e
    e
end
DataFrame(Check = ["Float32 element type preserved",
                   "Float32 applied jitter on PD matrix",
                   "Indefinite matrix exception type",
                   "Condition estimate recorded on error"],
          Value = [string(eltype(L_f32)),
                   string(j_f32),
                   string(typeof(indef_err)),
                   string(indef_err.cond !== nothing)])
```

### Correlated-Noise Steady-State Kalman System

`steady_state_kalman` supports correlated state and measurement shocks ``G = \operatorname{Cov}(\eta_t, \nu_t)`` as well as singular or zero measurement-noise matrices ``H`` by switching automatically from a ``2n \times 2n`` symplectic generalized Schur pencil to Van Dooren's QR-compressed extended pencil:

```@example inf_kalman
Tt_2 = [0.85 0.10; 0.0 0.60]
RQR_2 = [0.50 0.10; 0.10 0.30]
Z_2 = [1.0 0.5]
H_2 = reshape([0.25], 1, 1)
G_2 = reshape([0.08, 0.02], 2, 1)
ssk_corr = steady_state_kalman(Z_2, H_2, Tt_2, RQR_2; G=G_2)
report(ssk_corr)
```

### Multi-Step Forecast from the Consolidated Kernel

Forecasting the estimated Nile local-level state-space model propagates filtered state uncertainty forward and renders a structured `StateSpaceForecast`:

```@example inf_kalman
fc_nile = forecast(ll_nile, 6)
report(fc_nile)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `silent` | `Bool` | `false` | Suppress `@warn` diagnostics on pseudo-inverse fallback (`robust_inv`) or Cholesky jitter escalation (`safe_cholesky`, `safe_cholesky_jitter`). |
| `rcond_tol` | `Real` | `sqrt(eps(T))` | Reciprocal 1-norm condition threshold in `robust_inv` (`0` disables the near-singularity guard). |
| `rel_jitter` | `Real` | `1e-10` | Scale-relative diagonal ridge coefficient (multiplied by ``\operatorname{tr}(A)/n``) in `safe_cholesky` and `safe_cholesky_jitter`. |
| `G` | `Union{Nothing,AbstractMatrix}` | `nothing` | Optional ``n_{\text{state}} \times n_{\text{obs}}`` cross-covariance ``\operatorname{Cov}(\eta_t, \nu_t)`` in `steady_state_kalman`. |
| `init_mode` | `Symbol` | `:kappa` | Initial state covariance mode in `estimate_local_level` / `estimate_statespace` (`:kappa`, `:diffuse`, `:stationary`, `:explicit`). |
| `kappa` | `Real` | `1e6` | Diffuse prior variance scale when `init_mode` is `:kappa` or `:diffuse`. |

## Stored Results

| Type / Function | Key Fields / Return Value | Accessors |
|---|---|---|
| `SteadyStateKalman{T}` | `P_pred::Matrix{T}`, `P_filt::Matrix{T}`, `K_gain::Matrix{T}`, `F_innov::Matrix{T}`, `closed_loop_eigs::Vector{Complex{T}}` | `report`, `refs`, `show` |
| `StateSpaceModel{T}` | `Z`, `H`, `Tt`, `R`, `Q`, `filtered_state`, `smoothed_state`, `innovations`, `loglik`, `theta`, `converged` | `report`, `forecast`, `coef`, `loglikelihood`, `save_model` |
| `StateSpaceForecast{T}` | `mean`, `se`, `ci_lower`, `ci_upper`, `state`, `state_cov`, `obs_cov`, `horizon`, `conf_level` | `report`, `long_table`, `point_estimate`, `uncertainty_bounds` |
| `robust_inv` / `safe_cholesky` / `safe_cholesky_jitter` | Inverse or pseudo-inverse matrix; lower triangular `Cholesky` factor `L`; tuple `(L, applied_jitter)` | Preserves `ForwardDiff.Dual` partials |

## Methodology

### Riccati Pencil Escalation and Smoothing

`_solve_dare` (`src/math/kalman.jl`) solves the filtering DARE using a four-stage escalation ladder: (1) ``2n \times 2n`` generalized real Schur decomposition (`schur` + `ordschur!` selecting ``|\alpha| < |\beta|``) when ``H`` is well-conditioned; (2) Van Dooren's QR-compressed ``(2n + m) \times (2n + m) \to 2n \times 2n`` extended pencil when ``H`` is singular or ill-conditioned; (3) Structure-Preserving Doubling Algorithm (SDA) fallback; and (4) up to two Newton–Kleinman symmetrized Lyapunov polish steps backed by Bartels–Stewart fallback [bartels_stewart1972](@cite).

The consolidated forward kernel (`_kalman_filter!`), Rauch–Tung–Striebel smoother (`_rts_smoother` with optional lag-``j`` smoothed cross-covariances for EM M-steps), and Durbin–Koopman simulation smoother (`_simulation_smoother`) handle arbitrary missing-data masks (`NaN` row dropping per period) and rank-1 scalar specialization automatically [durbin_koopman2012](@cite).

### Error Diagnostics

- `safe_cholesky` and `safe_cholesky_jitter` throw `SingularSystemError` (with estimated `cond`) if all six scale-relative jitter escalations fail (for example, on strongly indefinite matrices).
- `steady_state_kalman` throws `ArgumentError` if matrix dimensions of `Z`, `H`, `Tt`, `RQR`, or `G` mismatch, or if the system is unstabilizable or undetectable so no stabilizing PSD DARE solution exists.
- Stationary Kalman initialization throws `ArgumentError` if the transition matrix spectral radius is ``\ge 1``, recommending `:diffuse` or `:kappa`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Nonlinear Numerical Solvers](@ref nonlinear_optimization_quadrature), [Error Taxonomy](@ref error_diagnostics), [Unobserved Components Models](@ref unobserved_components), [Numerical Kernels API](@ref api_math), [Core Infrastructure API](@ref api_core).

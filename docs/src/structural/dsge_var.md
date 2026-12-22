# [DSGE-VAR Prior Estimation](@id dsge_var)

Structural macroeconomic models impose tight cross-equation restrictions that reduce estimation variance but risk misspecification bias relative to unrestricted vector autoregressions. The DSGE-VAR(``\lambda``) framework of [del_negro_schorfheide2004](@citet) and [del_negro_etal2007](@citet) bridges this trade-off by translating the population second moments of a solved structural economy into a conjugate Normal–Inverse-Wishart dummy-observation prior weighted by hyperparameter ``\lambda``. `MacroEconometricModels.jl` supports population prior construction (`dsge_var_prior`), closed-form marginal likelihood profiling (`select_dsge_var_lambda`, `dsge_var_marginal_likelihood`), conjugate and hierarchical joint sampling (`estimate_dsge_var`, `DSGEVAR`), and structural DSGE-QR innovation accounting (`irf`, `fevd`, `historical_decomposition`, `forecast`, and `compare_dsge_svar_irf`).

## Syntax

```julia
# 1. Population-moment DSGE-VAR prior and closed-form lambda selection
prior_dv = dsge_var_prior(sol_or_sys, p, lambda, T_obs;
                          observables=nothing, include_intercept=true,
                          measurement_jitter=1e-8)
lml_val  = dsge_var_marginal_likelihood(sol_or_sys, Y, p, lambda;
                                        observables=nothing, include_intercept=true,
                                        measurement_jitter=1e-8)
profile  = select_dsge_var_lambda(sol_or_sys, Y, p; lambda_grid=nothing,
                                  observables=nothing, refine=true,
                                  include_intercept=true, measurement_jitter=1e-8)

# 2. Fixed-theta conjugate and hierarchical joint (theta, Phi, Sigma) estimation
post_fix = estimate_dsge_var(sol_or_sys, Y, p; lambda=:auto, observables=nothing,
                             include_intercept=true, measurement_jitter=1e-8,
                             n_draws=1000, rng=rng, seed=nothing, threaded=true,
                             dates=nothing)
post_jnt = estimate(prob, DSGEVAR(; p=4, lambda=1.0, method=:rwmh,
                                  include_intercept=true, measurement_jitter=1e-8,
                                  n_draws=400, burnin=150, n_particles=150,
                                  step_scale=0.05); rng=rng)

# 3. Structural DSGE-QR innovation accounting and IRF comparison
ir_dv = irf(post_fix, 16; method=:dsge_qr, rng=rng)
fv_dv = fevd(post_fix, 16; method=:dsge_qr)
hd_dv = historical_decomposition(post_fix; method=:dsge_qr)
fc_dv = forecast(post_fix, 12; rng=rng)
audit = compare_dsge_svar_irf(sol_or_sys, 4, 16)
```

## Quick Start

```@setup dsge_var
using MacroEconometricModels, Random

nk_dv = @model DNS2004NK begin
    @parameters begin
        beta  = 0.99
        tau   = 2.0
        kappa = 0.33
        psi1  = 1.50
        psi2  = 0.125
        rho_r = 0.70
        rho_g = 0.80
        rho_z = 0.55
        sig_r = 0.15
        sig_g = 0.50
        sig_z = 0.45
    end
    @variables y, pi, R, g, z, dy_q, pi_ann, R_ann
    @shocks begin
        eps_r ~ Normal(0, sig_r)
        eps_g ~ Normal(0, sig_g)
        eps_z ~ Normal(0, sig_z)
    end
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (1.0 / tau) * (R[t] - 𝔼[pi[t + 1]] - 𝔼[z[t + 1]]) + g[t] - 𝔼[g[t + 1]]
        :nkpc   => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * (y[t] - g[t])
        :taylor => R[t] = rho_r * R[t - 1] + (1.0 - rho_r) * (psi1 * pi[t] + psi2 * y[t]) + eps_r[t]
        :gov    => g[t] = rho_g * g[t - 1] + eps_g[t]
        :tech   => z[t] = rho_z * z[t - 1] + eps_z[t]
        :obs_y  => dy_q[t] = y[t] - y[t - 1] + z[t]
        :obs_pi => pi_ann[t] = 4.0 * pi[t]
        :obs_R  => R_ann[t] = 4.0 * R[t]
    end
    @steady_state begin
        y = 0.0; pi = 0.0; R = 0.0; g = 0.0; z = 0.0
        dy_q = 0.0; pi_ann = 0.0; R_ann = 0.0
    end
end

sol_dv = solve(nk_dv, Perturbation(; order=1))
qd_all = load_example(:fred_qd)
qd_raw = qd_all["1983Q4" => "2007Q4", ["GDPC1", "GDPCTPI", "FEDFUNDS"]]
X_raw  = to_matrix(qd_raw)
Y_raw  = hcat(100.0 .* diff(log.(X_raw[:, 1])),
              400.0 .* diff(log.(X_raw[:, 2])),
              X_raw[2:end, 3])
dts_dv = string.(qd_raw.dates[2:end])
ts_dv, _ = demean_data(TimeSeriesData(Y_raw;
                                      varnames=["dy_q", "pi_ann", "R_ann"],
                                      dates=dts_dv,
                                      frequency=Quarterly))
Y_dv = to_matrix(ts_dv)
```

Profile the closed-form Normal–Inverse-Wishart marginal data density across prior weights ``\lambda`` using `select_dsge_var_lambda` on demeaned US quarterly data (`GDPC1` growth, annualized `GDPCTPI` inflation, and `FEDFUNDS`, 1984Q1–2007Q4) with four VAR lags:

```@example dsge_var
prof_dv = select_dsge_var_lambda(sol_dv, Y_dv, 4; observables=[:dy_q, :pi_ann, :R_ann])
report(prof_dv)
```

Draw from the conjugate DSGE-VAR(``\hat{\lambda}``) posterior at the marginal-likelihood optimum (`lambda = :auto`) and inspect the posterior summary:

```@example dsge_var
post_dv = estimate_dsge_var(sol_dv, Y_dv, 4; lambda=:auto,
                            observables=[:dy_q, :pi_ann, :R_ann],
                            n_draws=400, dates=dts_dv, rng=Xoshiro(202609))
report(post_dv)
```

## Model Specification

In the three-shock New Keynesian economy of [del_negro_schorfheide2004](@citet), deviations of output ``\hat{y}_t``, quarterly inflation ``\hat{\pi}_t``, and the nominal rate ``\hat{R}_t`` map directly onto demeaned US quarterly observables ``(\Delta y_t, 4\hat{\pi}_t, 4\hat{R}_t)`` via the identities ``\Delta y_t = \hat{y}_t - \hat{y}_{t-1} + \hat{z}_t``, ``\pi_t^{\text{ann}} = 4\hat{\pi}_t``, and ``R_t^{\text{ann}} = 4\hat{R}_t``. Converted to canonical ABCD state-space form via [`to_abcd`](@ref) [fernandez_villaverde_rubio_ramirez_sargent_watson2007](@cite), let ``\Gamma_{yy}(\theta) = \mathbb{E}_\theta[y_t y_t']``, ``\Gamma_{xy}(\theta) = \mathbb{E}_\theta[x_t y_t']``, and ``\Gamma_{xx}(\theta) = \mathbb{E}_\theta[x_t x_t']`` denote the exact population second moments of the ``n`` observables ``y_t`` and ``k`` VAR(``p``) regressors ``x_t = (1, y_{t-1}', \dots, y_{t-p}')'`` computed via the discrete Lyapunov equation. Scaling these population moments by ``\lambda T`` artificial dummy observations induces a conjugate Normal–Inverse-Wishart prior over the reduced-form VAR parameters ``(\Phi, \Sigma_u)`` [del_negro_schorfheide2004](@cite):

```math
\Phi \mid \Sigma_u, \theta \sim \mathcal{MN}\!\Bigl(\Phi^*(\theta),\; \Sigma_u \otimes \bigl(\lambda T \, \Gamma_{xx}(\theta)\bigr)^{-1}\Bigr),
\qquad
\Sigma_u \mid \theta \sim \mathcal{IW}\!\Bigl(\lambda T \, \Sigma_u^*(\theta),\; \lambda T - k\Bigr),
```

where:
- ``\Phi^*(\theta) = \Gamma_{xx}(\theta)^{-1} \Gamma_{xy}(\theta)`` is the ``k \times n`` population VAR(``p``) projection implied by the structural model,
- ``\Sigma_u^*(\theta) = \Gamma_{yy}(\theta) - \Gamma_{xy}(\theta)' \Phi^*(\theta)`` is the ``n \times n`` population innovation covariance,
- ``\lambda \in [\lambda_{\min}, \infty]`` with ``\lambda_{\min} = (n + k + 1)/T`` controls prior weight on the structural cross-equation restrictions (``\lambda \to \lambda_{\min}`` approaches an unrestricted flat-prior VAR; ``\lambda = \infty`` enforces the dogmatic DSGE-projected VAR exactly),
- ``T`` is the effective VAR sample size (`T_raw - p`).

Combining this prior with the Gaussian VAR likelihood ``Y = X \Phi + U`` yields a closed-form Normal–Inverse-Wishart posterior ``p(\Phi, \Sigma_u \mid Y, \theta, \lambda)`` and closed-form marginal likelihood ``p_\lambda(Y \mid \theta)``. Structural identification rotates each reduced-form Cholesky factor ``L_u^{(s)}`` (``\Sigma_u^{(s)} = L_u^{(s)} L_u^{(s)\prime}``) by the DSGE QR orthogonal matrix ``\Omega^*(\theta)`` obtained from the model's contemporaneous impact matrix ``D(\theta) = L^*(\theta) \Omega^*(\theta)``:

```math
B_0^{(s)} = L_u^{(s)} \, \Omega^*(\theta^{(s)}),
\qquad
\hat{\lambda} = \arg\max_{\lambda \in [\lambda_{\min}, \infty]} \log p_\lambda(Y \mid \theta),
```

where:
- ``B_0^{(s)}`` is the ``n \times m`` structural impact matrix for posterior draw ``s``, inheriting sign and contemporaneous structure from the DSGE model while allowing data-driven reduced-form dynamics,
- ``\hat{\lambda}`` is an empirical index of inverse structural misspecification [del_negro_etal2007](@cite): high ``\hat{\lambda}`` favors the structural restrictions whereas low ``\hat{\lambda}`` signals systematic departures from the theoretical cross-equation dynamics.

## Empirical Usage

### Population Prior Inspection

[`dsge_var_prior`](@ref) constructs the population Normal–Inverse-Wishart moments and QR rotation matrix directly from any `DSGESolution`, `PerturbationSolution`, `HADSGESolution`, `ABCDSystem`, or `StateSpaceModel`:

```@example dsge_var
prior_dv = dsge_var_prior(sol_dv, 4, prof_dv.lambda_hat, size(Y_dv, 1) - 4;
                          observables=[:dy_q, :pi_ann, :R_ann])
report(prior_dv)
```

### Structural DSGE-QR Impulse Responses and Forecasts

Evaluating `irf` on `post_dv` applies the DSGE-QR rotation ``B_0^{(s)} = L_u^{(s)} \Omega^*`` draw by draw, while `forecast` produces predictive paths blending structural shrinkage with US VAR(4) dynamics:

```@example dsge_var
ir_dv = irf(post_dv, 12; method=:dsge_qr, rng=Xoshiro(303))
report(ir_dv)
```

```@example dsge_var
fc_dv = forecast(post_dv, 8; rng=Xoshiro(404))
report(fc_dv)
```

### Hierarchical Joint Structural Estimation

Passing `DSGEVAR(...)` to `estimate(prob, DSGEVAR(...))` integrates out ``(\Phi, \Sigma_u)`` analytically at every structural parameter draw ``\theta`` and samples the joint hierarchical posterior ``p(\theta, \Phi, \Sigma_u \mid Y, \lambda)`` via RWMH or SMC:

```@example dsge_var
pr_dv = @priors begin
    rho_g ~ BetaMS(0.80, 0.10)
    rho_z ~ BetaMS(0.55, 0.15)
end
prob_dv = EstimationProblem(nk_dv, [:dy_q, :pi_ann, :R_ann], Y_dv; priors=pr_dv)
post_joint = estimate(prob_dv, DSGEVAR(; p=4, lambda=prof_dv.lambda_hat,
                                       method=:rwmh, n_draws=150, burnin=60,
                                       step_scale=0.05);
                      rng=Xoshiro(505))
report(post_joint)
```

Because ``(\Phi, \Sigma_u)`` is marginalized analytically via the Normal–Inverse-Wishart ratio of multivariate gamma functions, hierarchical sampling only explores the low-dimensional structural parameter vector ``\theta`` before drawing conditional ``(\Phi^{(s)}, \Sigma_u^{(s)})`` matrices directly.

## Options

### Prior Weighting Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `p` | `Int` | `4` | VAR lag order in `DSGEVAR` (`p >= 1`; positional argument in `estimate_dsge_var`). |
| `lambda` | `Union{Symbol,Real}` | `1.0` (`:auto` in fixed-``\theta`` `estimate_dsge_var`) | Prior tightness weight (`:auto`, finite positive real ``\ge \lambda_{\min}``, or `Inf`). |
| `method` | `Symbol` | `:rwmh` | Structural parameter sampler in hierarchical mode (`:rwmh` or `:smc`). |
| `observables` | `Any` | `nothing` | Subset or ordering of endogenous variables observed in `Y`. |
| `include_intercept` | `Bool` | `true` | Include a constant intercept column in the VAR design matrix. |
| `measurement_jitter` | `Real` | `1e-8` | Small diagonal regularization added to ``\Gamma_{yy}`` when innovation covariances are near-singular. |
| `n_draws` | `Int` | `400` (`1000` in fixed-``\theta`` `estimate_dsge_var`) | Number of posterior draws retained. |
| `burnin` | `Int` | `150` | Initial RWMH burn-in draws discarded in hierarchical mode. |
| `n_particles` | `Int` | `150` | Outer SMC particle count when `method === :smc` in `DSGEVAR`. |
| `step_scale` | `Real` | `0.05` | RWMH proposal scale in unconstrained parameter space. |
| `refine` | `Bool` | `true` | Refine the grid optimum ``\hat{\lambda}`` using Brent optimization in `select_dsge_var_lambda`. |
| `lambda_grid` | `Any` | `nothing` | Optional custom grid of candidate ``\lambda`` values in `select_dsge_var_lambda`. |
| `threaded` | `Bool` | `true` | Enable multithreaded posterior draw sampling. |
| `dates` | `Union{Nothing,AbstractVector}` | `nothing` | Optional calendar date labels stored on `DSGEVARPosterior` for dated historical decompositions. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `DSGEVARPrior{T}` | `Gamma_yy`, `Gamma_xy`, `Gamma_xx`, `Phi_star`, `Sigma_u_star`, `Omega_star`, `lambda`, `lambda_min`, `T_obs`, `p`, `obs_names`, `shock_names` | `report(prior)` |
| `DSGEVARLambdaProfile{T}` | `lambdas`, `log_marginal_likelihoods`, `lambda_hat`, `logml_hat`, `logml_inf`, `lambda_min`, `p`, `T_obs`, `obs_names` | `report(prof)` |
| `DSGEVARPosterior{T}` | `B_draws`, `Sigma_draws`, `B0_draws`, `lambda`, `log_marginal_likelihood`, `n_draws`, `p`, `n`, `data`, `method`, `varnames`, `shock_names`, `theta_draws`, `param_names`, `log_posterior`, `acceptance_rate`, `dsge_prior`, `manifest` | `report(post)`, `marginal_likelihood`, `irf`, `fevd`, `historical_decomposition`, `forecast`, `compare_dsge_svar_irf` |

## Methodology

### Closed-Form Marginal Data Density

For any finite ``\lambda > \lambda_{\min}``, let ``\tilde{\Phi} = (\lambda T \Gamma_{xx} + X' X)^{-1} (\lambda T \Gamma_{xy} + X' Y)`` and ``\tilde{S} = (\lambda T \Gamma_{yy} + Y' Y) - (\lambda T \Gamma_{xy} + X' Y)' \tilde{\Phi}``. Integrating over ``(\Phi, \Sigma_u)`` yields the exact log marginal data density [del_negro_schorfheide2004](@cite)

```math
\begin{aligned}
\log p_\lambda(Y \mid \theta) &= -\frac{n T}{2}\ln\pi + \log \Gamma_n\!\left(\frac{(1+\lambda)T - k}{2}\right) - \log \Gamma_n\!\left(\frac{\lambda T - k}{2}\right) \\
&\quad + \frac{n}{2}\ln\frac{\lvert \lambda T \Gamma_{xx} \rvert}{\lvert \lambda T \Gamma_{xx} + X' X \rvert}
+ \frac{\lambda T - k}{2}\ln\lvert \lambda T \Sigma_u^* \rvert - \frac{(1+\lambda)T - k}{2}\ln\lvert \tilde{S} \rvert,
\end{aligned}
```

where:
- ``\Gamma_n(\cdot)`` is the ``n``-variate multivariate gamma function evaluated via `SpecialFunctions.logabsgamma`,
- ``\tilde{S}`` is the posterior Inverse-Wishart scale matrix with ``(1 + \lambda) T - k`` degrees of freedom,
- as ``\lambda \to \infty``, ``\log p_\lambda(Y \mid \theta)`` converges smoothly to the Gaussian log-likelihood evaluated at the dogmatic DSGE projection ``(\Phi^*(\theta), \Sigma_u^*(\theta))``.

[`select_dsge_var_lambda`](@ref) evaluates this formula across a logarithmic grid above ``\lambda_{\min}``, refines the interior peak by Brent's method (`refine = true`), and compares the finite optimum directly against `logml_inf` at ``\lambda = \infty``.

### Error Diagnostics

- `ArgumentError`: thrown when `p < 1`, when sample length satisfies `size(Y, 1) <= p`, when ``\lambda \le \lambda_{\min}`` (improper Inverse-Wishart prior), or when `observables` contains symbols absent from the structural solution.
- `SingularSystemError`: avoided on stochastically singular models by small positive `measurement_jitter` (`1e-8`); setting `measurement_jitter = 0` on rank-deficient systems raises a singularity error.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [State-Space Likelihood Estimation](@ref state_space_likelihood), [Sequential Monte Carlo Estimation](@ref sequential_monte_carlo), [ABCD Representation and Invertibility](@ref abcd_invertibility), [Impulse-Response Minimum-Distance Estimation](@ref impulse_response_matching), [Structural Macroeconomics API](@ref api_structural).

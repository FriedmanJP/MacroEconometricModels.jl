# [Linear-Quadratic-Gaussian Attention](@id lqg_rational_inattention)

Rational inattention models agents who face a finite Shannon mutual-information constraint or marginal attention shadow cost when processing noisy signals about dynamic economic states [sims2003, luo2008, miao_wu_young2022](@cite). `MacroEconometricModels.jl` unifies `AbstractInformationStructure` primitives (`Shannon`, `StickyInformation`, `CognitiveDiscounting`, `NoisyChannel`, `FullInformation`), declarative `@information` and `𝔼[... | :channel]` specifications, Sims–Luo LQG Kalman filtering (`RationalInattentionProblem`, `solve_ri_kalman`, `extract_lqg_ri`), Miao–Wu–Young control-feedback separation, state-space innovation accounting (`to_state_space`, `to_abcd`, `irf`, `fevd`, `simulate`), and likelihood estimation of attention capacity (`estimate_ri`).

## Syntax

```julia
# Information-structure primitives (AbstractInformationStructure)
FullInformation()
Shannon(; capacity=nothing, cost=nothing, units=:bits, noise=:common,
          cost_fn=ShannonEntropy(), rho_news=0.8)
StickyInformation(lambda; noise=:idiosyncratic)
CognitiveDiscounting(m; noise=:common)
NoisyChannel(H, Sigma_v; noise=:idiosyncratic)

# Declarative DSL inside @model or @block
@information Shannon(capacity=κ, units=:bits)
π_exp[t] = 𝔼[π[t + 1] | :firms]
π_lag[t] = 𝔼[π[t + 1] | :firms, t - 1]

# Tracking and general LQG problem constructors
prob = RationalInattentionProblem(A, B, H; M=nothing, B_u=nothing, beta=1.0,
                                  capacity=nothing, omega=nothing,
                                  channel=nothing, units=nothing,
                                  state_names=nothing, action_names=nothing,
                                  shock_names=nothing)
prob_lqg = RationalInattentionProblem(A, B; Q_x, R_u, N_xu=nothing, B_u=nothing,
                                      beta=1.0, capacity=nothing, omega=nothing,
                                      channel=nothing, units=nothing)

# Extraction, steady-state solver, state-space verbs, and estimation
ri  = extract_lqg_ri(econ; ss=nothing)
sol = solve_ri_kalman(prob; method=:water_filling, tol=1e-11, max_iter=2000,
                      warm_state=nothing)
ss  = to_state_space(sol; observables=:actions)
ir  = irf(sol, 12; observables=:actions)
fv  = fevd(sol, 12; observables=:actions)
sim = simulate(sol, 200; burn=100, rng=rng)
est = estimate_ri(prob, data; method=:mle, estimate_param=:capacity,
                  observables=:actions, cov_type=:hessian)
```

## Quick Start

```@setup lqg_ri
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202601)
```

Solve the scalar permanent-income tracking problem of [luo2008](@citet) using `Presets.luo_2008`, `extract_lqg_ri`, and `solve_ri_kalman`, then inspect the optimal Kalman gain, shadow cost, and expected tracking loss:

```@example lqg_ri
e_luo = Presets.luo_2008(; rho=0.9, sigma=1.0, beta=0.99, capacity=0.5)
ri_luo = extract_lqg_ri(e_luo)
sol_luo = solve_ri_kalman(ri_luo.problem)
report(sol_luo)
```

Declare a discounted LQG problem with endogenous control feedback ``B_u \neq 0`` using `@optimize` and `@information Shannon(...)` to invoke Miao–Wu–Young control-feedback separation:

```@example lqg_ri
mwy = @model MWYControl begin
    @parameters ρ = 0.95 b_u = 0.3 σ = 1.0 β = 0.95 q = 1.0 r = 0.5 κ = 0.75
    @variables x, u
    @shocks ε ~ Normal(0, σ)
    @equations begin
        :state => x[t] = ρ * x[t - 1] + b_u * u[t - 1] + ε[t]
    end
    @optimize begin
        @information Shannon(capacity=κ, units=:bits)
        @objective discount=β flow=(-(q * x[t]^2 + r * u[t]^2))
        @choose u
    end
end
sol_mwy = solve(mwy)
report(sol_mwy)
```

## Model Specification

In the discounted linear-quadratic-Gaussian rational inattention framework of [sims2003](@citet), [luo2008](@citet), and [miao_wu_young2022](@citet), an agent observes endogenous Gaussian signals ``s_t = Y' x_t + \psi_t`` about an ``n``-dimensional latent state ``x_t`` driven by standard normal fundamental shocks ``w_t \sim \mathcal{N}(0, I_m)`` and chooses an action ``u_t \in \mathbb{R}^d`` to minimize discounted quadratic loss subject to a Shannon mutual-information penalty:

```math
x_t = A x_{t-1} + B_u u_{t-1} + B w_t,
\qquad
\min_{\{u_t, \mathcal{I}_t\}} \; \mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t \left[ x_t' Q_x x_t + 2 x_t' N_{xu} u_t + u_t' R_u u_t + \omega \, \mathcal{I}(x_t; s_t \mid s^{t-1}) \right],
```

where:
- ``A \in \mathbb{R}^{n \times n}`` and ``B \in \mathbb{R}^{n \times m}`` govern autonomous state transitions and fundamental shock loadings, while ``B_u \in \mathbb{R}^{n \times d}`` optionally introduces endogenous control feedback (`nothing` in pure tracking problems),
- ``(Q_x, N_{xu}, R_u)`` define general quadratic stage loss with ``Q_x \succeq 0`` and ``R_u \succ 0``, specializing in pure tracking mode to ``(u_t - H' x_t)' M (u_t - H' x_t)`` where ``H \in \mathbb{R}^{n \times d}`` and ``M \succeq 0``,
- ``\beta \in (0, 1]`` is the subjective discount factor and ``\omega \ge 0`` is the shadow price per nat of conditional Shannon mutual information ``\mathcal{I}(x_t; s_t \mid s^{t-1}) = \tfrac{1}{2} \ln\bigl(|\Sigma_{\text{prior}}| / |\Sigma_{\text{post}}|\bigr)`` (converting bits and nats via ``1\text{ bit} = \ln 2\text{ nats}``).

When ``B_u \neq 0`` or general ``(Q_x, N_{xu}, R_u)`` costs are supplied, the LQG separation theorem [miao_wu_young2022](@cite) decouples control from information choice: the certainty-equivalent discrete algebraic Riccati equation yields the linear feedback rule ``u_t = F_{\text{LQR}} \hat{x}_{t|t}`` and effective attention benefit matrix

```math
\Omega_{\text{base}} = F_{\text{LQR}}' \bigl(R_u + \beta B_u' P B_u\bigr) F_{\text{LQR}},
\qquad
\Omega_{\text{eff}} = \Omega_{\text{base}} + \beta A' \Xi A,
```

where:
- ``P \succeq 0`` is the stabilizing Riccati value matrix of the full-information LQR control problem,
- ``F_{\text{LQR}} = -(R_u + \beta B_u' P B_u)^{-1}(N_{xu}' + \beta B_u' P A)`` stabilizes the closed-loop transition ``A + B_u F_{\text{LQR}}``,
- ``\Xi \succeq 0`` is the steady-state marginal shadow value of reducing posterior state uncertainty ``\Sigma_{\text{post}}``.

Complementing `Shannon`, `StickyInformation` models infrequent updating with Poisson hazard ``\lambda \in [0, 1]`` [mankiw_reis2002](@cite), `CognitiveDiscounting` applies behavioral discounting ``m \in [0, 1]`` [gabaix2020](@cite), `NoisyChannel` specifies exogenous linear-Gaussian signals, and `FullInformation` recovers full-information rational expectations (FIRE). For discrete-choice rational inattention under the generalized multinomial logit [matejka_mckay2015](@cite), see [`estimate_ri_logit`](@ref).

## Empirical Usage

### Multivariate Attention Allocation

In a two-state macro pricing economy where output and marginal cost co-move, a firm with ``\kappa = 1.2`` bits allocates attention endogenously across principal components of the whitened benefit matrix. Calling `report` on both the problem specification and its solution reveals the optimal signal rank, endogenous signal loadings, and processing-noise variances:

```@example lqg_ri
A2 = [0.85 0.10; 0.00 0.70]
B2 = [1.0 0.0; 0.0 0.7]
H2 = [1.0 0.25; 0.35 0.90]
prob2 = RationalInattentionProblem(A2, B2, H2; capacity=1.2, units=:bits,
                                   state_names=["Output", "Cost"],
                                   action_names=["Price", "Wage"],
                                   shock_names=["Demand", "Supply"])
sol2 = solve_ri_kalman(prob2)
report(sol2)
```

### State-Space Innovation Accounting

Once solved, `to_state_space`, `to_abcd`, `irf`, `fevd`, and `simulate` form the exact ``2n``-dimensional augmented state space over ``(x_t', \hat{x}_{t|t}')'`` driven by fundamental shocks ``w_t`` alongside orthogonal endogenous processing-noise shocks ``\psi_t \sim \mathcal{N}(0, \Sigma_\psi)``:

```@example lqg_ri
ir2 = irf(sol2, 10; observables=:actions)
report(ir2)
```

```@example lqg_ri
fv2 = fevd(sol2, 10; observables=:actions)
report(fv2)
```

Endogenous processing noise accounts for a substantial share of short-run action variance while dampening initial price and wage responses relative to full information, producing gradual adjustment as additional noisy signals arrive.

### Likelihood Estimation of Attention Capacity

[`estimate_ri`](@ref) estimates the attention capacity ``\kappa`` (or shadow cost ``\omega``) directly from observed actions or states via warm-started Kalman maximum likelihood (`method = :mle`) or adaptive Bayesian RWMH (`method = :bayes`), and reports an exact boundary-mixture ``\tfrac{1}{2}\chi^2(0) + \tfrac{1}{2}\chi^2(1)`` likelihood-ratio test against full-information rational expectations (``\kappa = \infty``):

```@example lqg_ri
sim_luo = simulate(sol_luo, 200; rng=rng)
est_luo = estimate_ri(ri_luo.problem, sim_luo.actions; method=:mle,
                      estimate_param=:capacity, observables=:actions)
report(est_luo)
```

Maximum likelihood accurately recovers the calibrated ``\kappa = 0.5`` bits from 200 observations of agent actions and strongly rejects the full-information null.

## Options

### Problem Specification Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `capacity` | `Union{Nothing,Real}` | `nothing` | Shannon capacity constraint ``\kappa \ge 0`` (`0.0` and `Inf` allowed; exclusive with `omega`/`cost`/`channel`). |
| `omega` | `Union{Nothing,Real}` | `nothing` | Marginal shadow attention cost ``\omega \ge 0`` on `RationalInattentionProblem`. |
| `cost` | `Union{Nothing,Real}` | `nothing` | Marginal shadow attention cost ``\omega \ge 0`` on `Shannon` (exclusive with `capacity`). |
| `channel` | `Union{Nothing,Shannon}` | `nothing` | Explicit `Shannon` channel specification forwarded to `RationalInattentionProblem`. |
| `units` | `Symbol` | `:bits` | Information units (`:bits` or `:nats`; `nothing` on `RationalInattentionProblem` infers `:bits` for capacity and `:nats` for `omega`). |
| `noise` | `Symbol` | `:common` | Signal noise structure (`:common` or `:idiosyncratic`; defaults to `:idiosyncratic` on `StickyInformation` and `NoisyChannel`). |
| `cost_fn` | `AbstractInformationCost` | `ShannonEntropy()` | Information cost functional attached to `Shannon`. |
| `rho_news` | `Real` | `0.8` | Sequence-space news-anticipation decay parameter in ``[0, 1]`` on `Shannon`. |
| `M` | `Union{Nothing,Real,AbstractMatrix}` | `nothing` | Symmetric PSD tracking weight matrix (defaults to ``I_d``). |
| `B_u` | `Union{Nothing,Real,AbstractVecOrMat}` | `nothing` | Optional ``n \times d`` control-feedback matrix activating Miao–Wu–Young LQG separation. |
| `Q_x` | `Union{Nothing,Real,AbstractMatrix}` | `nothing` | Symmetric PSD state stage-loss matrix in general LQG mode. |
| `N_xu` | `Union{Nothing,Real,AbstractVecOrMat}` | `nothing` | Optional ``n \times d`` state-action cross-loss matrix in general LQG mode. |
| `R_u` | `Union{Nothing,Real,AbstractMatrix}` | `nothing` | Positive-definite action stage-loss matrix in general LQG mode. |
| `beta` | `Real` | `1.0` | Discount factor in ``(0, 1]``. |

### Solver Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `method` | `Symbol` | `:water_filling` | Fixed-point algorithm in `solve_ri_kalman` (`:water_filling` or `:logdet_barrier`); `:mle` or `:bayes` in `estimate_ri`. |
| `tol` | `Real` | `1e-11` | Sup-norm convergence tolerance in `solve_ri_kalman`. |
| `max_iter` | `Int` | `2000` | Maximum outer fixed-point iterations in `solve_ri_kalman`. |
| `warm_state` | `Any` | `nothing` | Optional warm start (`SimsKalmanSolution` or tuple) accelerating repeated solves. |
| `estimate_param` | `Symbol` | `:capacity` | Primary estimated attention parameter in `estimate_ri` (`:capacity` or `:omega`). |
| `cov_type` | `Symbol` | `:hessian` | MLE covariance estimator in `estimate_ri` (`:hessian` or `:sandwich`). |
| `n_draws` | `Int` | `1000` | Posterior RWMH draws when calling `estimate_ri(...; method=:bayes)`. |
| `burnin` | `Int` | `250` | Burn-in draws discarded when calling `estimate_ri(...; method=:bayes)`. |
| `step_scale` | `Real` | `0.1` | Initial RWMH proposal scale in `estimate_ri(...; method=:bayes)`. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `RationalInattentionProblem{T}` | `A`, `B`, `H`, `M`, `B_u`, `Q_x`, `N_xu`, `R_u`, `beta`, `capacity`, `omega`, `units`, `channel`, `state_names`, `action_names`, `shock_names` | `report(prob)`, `solve_ri_kalman(prob)`, `solve_ri_transition(prob, Sigma_init)` |
| `SimsKalmanSolution{T}` | `problem`, `Sigma_prior`, `Sigma_post`, `Omega_benefit`, `omega`, `capacity_bits`, `capacity_nats`, `signal_rank`, `Y_signal`, `Sigma_psi`, `K_gain`, `F_policy`, `expected_loss`, `converged`, `iterations`, `method` | `report(sol)`, `to_state_space`, `to_abcd`, `irf`, `fevd`, `simulate`, `implied_cg_slope`, `apply_information` |
| `RIEstimationResult{T}` | `params`, `param_names`, `vcov_mat`, `stderr`, `capacity`, `omega`, `loglik`, `loglik_fullinfo`, `lr_stat`, `lr_pvalue`, `aic`, `bic`, `n_obs`, `method`, `estimate_param`, `solution`, `draws`, `acceptance_rate`, `converged`, `manifest` | `report(est)`, `coef`, `coefnames`, `vcov`, `stderror`, `confint`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual` |

## Methodology

### Whitened Water-Filling Fixed Point

At each outer iteration, given prior error covariance ``\Sigma_{\text{prior}} = A \Sigma_{\text{post}} A' + B B'`` and effective benefit ``\Omega_{\text{eff}} = \Omega_{\text{base}} + \beta A' \Xi A``, [`solve_ri_kalman`](@ref) eigendecomposes the whitened symmetric matrix ``\Sigma_{\text{prior}}^{1/2} \Omega_{\text{eff}} \Sigma_{\text{prior}}^{1/2} = U \operatorname{diag}(d_1, \dots, d_n) U'`` [miao_wu_young2022](@cite). Principal direction ``i`` receives active attention if and only if ``2 d_i > \omega``, shrinking posterior variance along mode ``i`` by ``\min(1, \omega / (2 d_i))`` and endogenously determining the optimal signal rank ``r_s = \#\{i : 2 d_i > \omega\}``:

```math
\Sigma_{\text{post}} = \Sigma_{\text{prior}}^{1/2} \, U \, \operatorname{diag}\!\left(\min\!\left(1,\, \frac{\omega}{2 d_i}\right)\right) U' \, \Sigma_{\text{prior}}^{1/2},
```

where:
- ``U`` is the orthogonal eigenvector matrix of ``\Sigma_{\text{prior}}^{1/2} \Omega_{\text{eff}} \Sigma_{\text{prior}}^{1/2}``,
- ``d_i \ge 0`` are its non-negative eigenvalues measuring marginal quadratic tracking benefits per unit of whitened variance,
- ``\omega \ge 0`` is the shadow price per nat solved directly in shadow-cost mode or bracketed by Brent's method in capacity mode so that ``\tfrac{1}{2} \sum_{i : 2 d_i > \omega} \ln(2 d_i / \omega) = \kappa_{\text{nats}}``.

Anderson acceleration converges the coupled ``(\Sigma_{\text{post}}, \Xi)`` fixed point rapidly, with exact closed-form fast paths for scalar systems (`n = 1`) and boundary limits (``\kappa \in \{0, \infty\}``, ``\omega \in \{0, \infty\}``). Passing `method = :logdet_barrier` solves the equivalent convex Cholesky precision program via L-BFGS as an independent cross-check.

### Error Diagnostics

- `ArgumentError`: thrown by `RationalInattentionProblem` or `solve_ri_kalman` if both or neither of `capacity` and `omega` are provided, if `M`, `Q_x`, or `R_u` violates symmetry or definiteness, if an unstable eigenmode of ``A`` is undetectable through ``\Omega_{\text{base}}``, or if ``\kappa_{\text{nats}} \le \sum_{|\lambda_i(A)| > 1} \ln |\lambda_i(A)|`` (violating the Sims rate-distortion stabilizability threshold).
- `SpecificationError`: thrown by `extract_lqg_ri` when `@information` or `@optimize` declarations are missing or non-quadratic.
- `DSGESolveError`: thrown if the certainty-equivalent control DARE fails to admit a stabilizing feedback matrix ``F_{\text{LQR}}``.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [General-Equilibrium Attention](@ref equilibrium_attention), [Dynamic Rational Inattention](@ref dynamic_attention), [State-Space Likelihood Estimation](@ref state_space_likelihood), [ABCD Representation and Invertibility](@ref abcd_invertibility), [Structural Macroeconomics API](@ref api_structural).

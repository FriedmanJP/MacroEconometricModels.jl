# [Rational Inattention & Information Frictions](@id rational_inattention)

Models and solves macroeconomic and structural environments with endogenous information acquisition and imperfect attention under `AbstractInformationStructure` primitives (`Shannon`, `StickyInformation`, `CognitiveDiscounting`, `NoisyChannel`, `FullInformation`). The module unifies declarative `@information` and `𝔼[... | :channel]` specifications, Sims–Luo linear-quadratic-Gaussian (LQG) filtering with Miao–Wu–Young control-feedback separation, ``K``-block Maćkowiak–Wiederholt equilibrium attention allocation, Afrouzi–Yang dynamic transition paths, pre-GE sequence-space Jacobian decoration, and structural estimation with Coibion–Gorodnichenko forecast-revision tests.

## Syntax

```julia
# Information-structure primitives (AbstractInformationStructure / AbstractInformationCost)
FullInformation()
Shannon(; capacity=nothing, cost=nothing, units=:bits, noise=:common,
          cost_fn=ShannonEntropy(), rho_news=0.8)
StickyInformation(lambda; noise=:idiosyncratic)
CognitiveDiscounting(m; noise=:common)
NoisyChannel(H, Sigma_v; noise=:idiosyncratic)

# Declarative DSL inside @model / @block / @agent
@information Shannon(capacity=κ, units=:bits)
@information :firms begin
    channel = Shannon(capacity=κ, units=:bits)
    noise = :idiosyncratic
    discount = β
    :agg  => track(q[t], weight=1.0)
    :idio => track(z[t], weight=1.0)
end
# Channel-conditioned expectations in @equations or @observe
π_exp[t] = 𝔼[π[t + 1] | :firms]
π_lag[t] = 𝔼[π[t + 1] | :firms, t - 1]

# Steady-state LQG solver, dynamic transitions, and K-block equilibrium
prob = RationalInattentionProblem(A, B, H; M=nothing, B_u=nothing, beta=1.0,
                                  capacity=nothing, omega=nothing, channel=nothing, units=nothing)
prob_lqg = RationalInattentionProblem(A, B; Q_x, R_u, N_xu=nothing, B_u=nothing, beta=1.0,
                                      capacity=nothing, omega=nothing, channel=nothing, units=nothing)
sol = solve_ri_kalman(prob; method=:water_filling, tol=1e-11, max_iter=2000, warm_state=nothing)
ri  = extract_lqg_ri(econ; ss=nothing)
dyn = solve_ri_transition(prob, Sigma_init; n_periods=100, omega_path=nothing,
                          capacity_path=nothing, tol=1e-10, max_iter=500, damping=0.7)
mb  = MultiBlockRIProblem(blocks; capacity=nothing, omega=nothing, channel=nothing,
                          units=nothing, strategic_complementarity=0.85, horizon=40)
mw  = solve_mw_attention(mb; tol=1e-8, max_iter=200)

# Pre-GE SSJ decoration, estimation, and Coibion-Gorodnichenko diagnostics
econ_ri = with_information(econ, :household => Shannon(capacity=0.5))
J_ri    = apply_information(J, info)
est     = estimate_ri(build_or_prob, data; method=:mle, estimate_param=:capacity, cov_type=:hessian)
cg      = test_coibion_gorodnichenko(realized, forecast_now, forecast_lag; hac_lags=:auto)
slope   = implied_cg_slope(sol; horizon=1, weights=nothing)
```

## Quick Start

```@setup ri
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(202601)
```

Extract the exact LQG representation from `Presets.luo_2008` via `extract_lqg_ri`, verifying the scalar permanent-income tracking matrices:

```@example ri
e_luo = Presets.luo_2008(; rho=0.9, sigma=1.0, beta=0.99, capacity=0.5)
ri_luo = extract_lqg_ri(e_luo)
(kind=ri_luo.kind, A=ri_luo.A[1, 1], B=ri_luo.B[1, 1], H=ri_luo.H[1, 1],
 capacity_bits=ri_luo.problem.capacity)
```

Declare an LQG problem with endogenous control feedback ``B_u \neq 0`` using `@optimize` and `@information Shannon(...)`, extracting the Miao–Wu–Young control DARE feedback rule:

```@example ri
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
ri_mwy = extract_lqg_ri(mwy)
(B_u=ri_mwy.B_u[1, 1], F_LQR=round(ri_mwy.F_LQR[1, 1]; digits=4),
 rho_cl=round(abs(0.95 + 0.3 * ri_mwy.F_LQR[1, 1]); digits=4))
```

Solve the scalar Luo (2008) tracking problem and verify exact agreement with the analytical Kalman gain ``G = 1 - 2^{-2\kappa}``:

```@example ri
sol_luo = solve_ri_kalman(ri_luo.problem)
(gain=round(sol_luo.K_gain[1, 1]; digits=6),
 exact_gain=round(1.0 - 2.0^(-2.0 * 0.5); digits=6),
 omega_nat=round(sol_luo.omega; digits=4),
 loss=round(sol_luo.expected_loss; digits=4))
```

## Specification & Usage

### Information Primitives, `@information`, and Channel Expectations

All information frictions inherit from `AbstractInformationStructure` and compose across `@block`, `@model`, `@agent`, and `@observe`. `Shannon` parameterizes a mutual-information channel using either a capacity bound ``\kappa \ge 0`` (including ``0`` and ``\infty``) or marginal shadow cost ``\omega \ge 0`` under `cost_fn = ShannonEntropy()` (subtype of `AbstractInformationCost`), with exact bit-to-nat conversions (`information_capacity_nats`, `information_capacity_bits`, `information_cost_per_nat`, `information_cost_per_bit`). `StickyInformation` implements Mankiw–Reis infrequent updating with hazard ``\lambda \in [0, 1]`` [mankiw_reis2002](@cite), `CognitiveDiscounting` implements Gabaix behavioral attention ``m \in [0, 1]`` [gabaix2020](@cite), `NoisyChannel` specifies exogenous linear-Gaussian signals ``s_t = H x_t + v_t``, and `FullInformation` recovers full-information rational expectations (FIRE). Inside equations and observation blocks, `𝔼[expr | :channel]` and `𝔼[expr | :channel, t - k]` condition expectations on a declared `@information` channel (defaulting to consensus expectations under `noise = :idiosyncratic`).

### LQG Rational Inattention and Control-Feedback Separation

In the discounted LQG environment of Sims [sims2003](@cite), Luo [luo2008](@cite), and Miao, Wu & Young [miao_wu_young2022](@cite), the ``n``-dimensional state ``x_t`` evolves linearly with optional control feedback ``B_u u_{t-1}`` while the agent minimizes discounted quadratic stage loss subject to a Shannon mutual-information constraint:

```math
x_t = A x_{t-1} + B_u u_{t-1} + B w_t, \qquad \min_{\{u_t, \mathcal{I}_t\}} \; \mathbb{E}_0 \sum_{t=0}^{\infty} \beta^t \left[ x_t' Q_x x_t + 2 x_t' N_{xu} u_t + u_t' R_u u_t + \omega \, \mathcal{I}(x_t; s_t \mid s^{t-1}) \right],
```

where:
- ``x_t \in \mathbb{R}^{n}`` is the unobserved state vector and ``w_t \sim \mathcal{N}(0, I_m)`` are standard Gaussian fundamental shocks,
- ``u_t \in \mathbb{R}^{d}`` is the action vector with feedback loading ``B_u \in \mathbb{R}^{n \times d}`` (`nothing` in pure tracking problems),
- ``(Q_x, N_{xu}, R_u)`` define general quadratic stage loss (specializing to ``(u_t - H' x_t)' M (u_t - H' x_t)`` in tracking mode),
- ``\beta \in (0, 1]`` is the discount factor and ``\omega \ge 0`` is the marginal cost per nat of mutual information ``\mathcal{I}(x_t; s_t \mid s^{t-1}) = \tfrac{1}{2} \ln(|\Sigma_{\text{prior}}| / |\Sigma_{\text{post}}|)``.

Under the LQG separation principle (`B_u !== nothing` or general `(Q_x, N_xu, R_u)`), the optimal policy ``u_t = F_{\text{LQR}} \hat{x}_{t|t}`` solves the certainty-equivalent control DARE, inducing an effective quadratic tracking matrix ``\Omega_{\text{base}} = F_{\text{LQR}}' M_{\text{eff}} F_{\text{LQR}}`` for the attention filter. Calling `solve(econ)` on `Presets.sims_2003`, `Presets.luo_2008`, or any `@model` with `@optimize` + `@information Shannon(...)` dispatches automatically through `extract_lqg_ri` and `solve_ri_kalman`:

```@example ri
sol_mwy = solve_ri_kalman(ri_mwy.problem)
report(sol_mwy)
```

Once solved, `to_state_space`, `to_abcd`, `irf`, `fevd`, and `simulate` construct the exact augmented ``2n``-state representation over ``[x_t'; \hat{x}_{t|t}']'`` driven by orthogonal fundamental shocks ``w_t`` and endogenous processing noise ``\psi_t \sim \mathcal{N}(0, \Sigma_\psi)``:

```@example ri
A2 = [0.85 0.10; 0.00 0.70]
B2 = [1.0 0.0; 0.0 0.7]
H2 = [1.0 0.25; 0.35 0.90]
prob2 = RationalInattentionProblem(A2, B2, H2; capacity=1.2, units=:bits,
                                   state_names=["Output", "Cost"],
                                   action_names=["Price", "Wage"],
                                   shock_names=["Demand", "Supply"])
sol2 = solve_ri_kalman(prob2)
ir2 = irf(sol2, 10; observables=:actions)
fv2 = fevd(sol2, 10; observables=:actions)
(signal_rank=sol2.signal_rank,
 impact_price_demand=round(ir2.values[1, 1, 1]; digits=4),
 ri_noise_share_h1=round(sum(fv2.proportions[1, 3:end, 1]); digits=4))
```

Notice that endogenous processing noise accounts for a substantial share of short-run action variance while dampening impact responses relative to FIRE. Both `method = :water_filling` and `method = :logdet_barrier` solve the same multivariate fixed point and agree to solver tolerance.

### Multi-Block Equilibrium Attention (Maćkowiak–Wiederholt)

In the ``K``-block price-setting framework of Maćkowiak & Wiederholt [mackowiak_wiederholt2009](@cite) and [mackowiak_wiederholt2015](@cite), firms allocate a shared Shannon capacity budget ``\kappa`` across ``K \ge 2`` independent shock blocks (each potentially multi-shock with ``m_k \ge 1`` innovations) subject to per-block strategic complementarities ``r_k \in [0, 1)``:

```math
\max_{\sum_{k=1}^{K} \kappa_k \le \kappa} \; -\sum_{k=1}^{K} L_k(\kappa_k) \qquad \text{subject to} \qquad p_{k,t}^{*} = (1 - r_k) q_{k,t} + r_k \bar{p}_{k,t},
```

where:
- ``\kappa_k \ge 0`` is the equilibrium mutual information devoted to block ``k \in \{1, \dots, K\}`` at common shadow cost ``\omega``,
- ``L_k(\kappa_k)`` is block ``k``'s steady-state LQG tracking loss,
- ``r_k \in [0, 1)`` is the strategic complementarity parameter for block ``k`` and ``\bar{p}_{k,t} = \bar{\mathbb{E}}_t[p_{k,t}^{*}]`` is the consensus price response.

Construct `MultiBlockRIProblem` directly, via `Presets.mackowiak_wiederholt_2009`, or via multi-block `@information :firms begin ... end`, and solve with `solve_mw_attention` (or `solve(mb, RationalInattention())`). Every block retains its full `horizon × m_k` impulse-response matrices (`price_irfs`, `output_irfs`) with zero shock-column truncation:

```@example ri
p_agg = RationalInattentionProblem(0.90, 0.01, 1.0; beta=0.99, omega=0.01)
p_id  = RationalInattentionProblem(0.50, 0.05, 1.0; beta=0.99, omega=0.01)
mb_pe = MultiBlockRIProblem([:agg => p_agg, :idio => p_id];
                            omega=0.002, strategic_complementarity=0.0, horizon=12)
report(mb_pe)
```

```@example ri
sol_pe = solve_mw_attention(mb_pe)
(kappa_agg_pe=round(sol_pe.kappa_agg; digits=4),
 kappa_idio_pe=round(sol_pe.kappa_idio; digits=4))
```

Enabling strategic complementarity (`r = 0.75`) reduces attention to aggregate demand and produces sluggish aggregate pricing with persistent real output effects:

```@example ri
e_mw = Presets.mackowiak_wiederholt_2009(; rho_agg=0.90, sigma_agg=0.01,
                                           rho_idio=0.50, sigma_idio=0.05, capacity=1.5)
sol_mw = solve(e_mw; strategic_complementarity=0.75, horizon=16, tol=1e-6)
report(sol_mw)
```

Because idiosyncratic cost shocks have five times the volatility of aggregate demand, firms allocate the majority of capacity to `:idio`, amplifying real output persistence under strategic complementarity.

### Dynamic Attention Transitions (Afrouzi–Yang)

When prior uncertainty ``\Sigma_{1|0} = \Sigma_{\text{init}}`` starts away from its stationary fixed point—or when `omega_path` or `capacity_path` exhibits a temporary or permanent regime shift—`solve_ri_transition` (and the unified `transition` verb) computes the finite-horizon forward–backward path of [afrouzi_yang2021](@cite) anchored at the terminal regime steady state ``\Xi_{T_{\text{path}}+1} = \Xi_{\text{ss}}``:

```math
\Sigma_{t+1|t} = A \Sigma_{t|t} A' + B B', \qquad \Omega_{\text{eff},t} = \Omega_{\text{base}} + \beta A' \Xi_{t+1} A,
```

where:
- ``\Sigma_{t|t-1}`` and ``\Sigma_{t|t}`` are the date-``t`` prior and posterior state error covariances,
- ``\Omega_{\text{eff},t}`` is the date-``t`` marginal value of information incorporating continuation shadow value ``\Xi_{t+1}``.

```@example ri
prob_dyn = RationalInattentionProblem(A2, B2, H2; beta=0.96, omega=0.45)
sol_dyn_ss = solve_ri_kalman(prob_dyn)
dyn = solve_ri_transition(prob_dyn, 4.0 * sol_dyn_ss.Sigma_prior; n_periods=40, tol=1e-9)
report(dyn)
```

Elevated initial uncertainty generates an endogenous attention spike at ``t = 1`` before decaying monotonically toward the stationary allocation. Per-period signal structures `(Y_path, K_path, Sigma_psi_path)` are stored so `simulate(dyn; rng=rng)` simulates paths directly along the transition.

### Pre-GE Sequence-Space Decoration (`with_information` & `apply_information`)

In heterogeneous-agent and multi-block sequence-space models, information frictions must attenuate private-sector block Jacobians **before** general-equilibrium closure while leaving the deterministic steady state unchanged by first-order certainty equivalence. `with_information(blk, info)` and `with_information(econ, :blk => info)` wrap blocks in `InformationDecoratedBlock` or `AgentInformationBlock` so `block_jacobian` invokes `apply_information(J, info)` in ``O(T^2)`` time across `FullInformation`, `CognitiveDiscounting`, `StickyInformation`, `Shannon`, `NoisyChannel`, `SimsKalmanSolution`, and `MultiBlockRISolution`:

```@example ri
fwd_fire = @block FwdFire begin
    @inputs x
    @outputs y
    @equations begin
        :eq => y[t] = 0.5 * x[t] + 0.5 * x[t + 1]
    end
end
fwd_ri = with_information(fwd_fire, Shannon(capacity=0.5))
J_fire = block_jacobian(fwd_fire, 8; inputs=Dict(:x => 1.0))[(:y, :x)]
J_ri   = block_jacobian(fwd_ri, 8; inputs=Dict(:x => 1.0))[(:y, :x)]
J_cd   = apply_information(J_fire, CognitiveDiscounting(0.6))
J_si   = apply_information(J_fire, StickyInformation(0.25))
(lead_fire=round(J_fire[1, 2]; digits=4), lead_ri=round(J_ri[1, 2]; digits=4),
 lead_cd=round(J_cd[1, 2]; digits=4), lead_si=round(J_si[1, 2]; digits=4))
```

All three information frictions leave contemporaneous impact (`J[1, 1] = 0.5`) intact while attenuating forward anticipation (`J[1, 2]`), which subsequently propagates through the GE Jacobian closure `H_U \ H_Z`.

### Forecast-Revision Diagnostics, Estimation, and Discrete-Choice RI

Coibion & Gorodnichenko [coibion_gorodnichenko2015](@cite) test information rigidity by regressing *ex post* forecast errors on *ex ante* forecast revisions:

```math
y_{t+h} - F_t y_{t+h} = \alpha + \beta_{\text{CG}} \left(F_t y_{t+h} - F_{t-1} y_{t+h}\right) + e_{t+h}, \qquad \beta_{\text{CG}} = \frac{1 - G}{G},
```

where:
- ``F_t y_{t+h}`` is the date-``t`` consensus forecast of ``y_{t+h}`` and ``\beta_{\text{CG}} > 0`` indicates delayed belief updating,
- ``G = (1 + \beta_{\text{CG}})^{-1}`` is the implied scalar Kalman gain and ``\hat{\kappa} = -\tfrac{1}{2} \log_2(1 - G)`` is the implied bit capacity,
- ``e_{t+h}`` is the forecast error evaluated with Newey–West HAC standard errors and `TDist(n_obs - 2)` inference.

`implied_cg_slope(sol; horizon=1)` computes the exact population ``\beta_{\text{CG}}(h)`` for any multivariate `SimsKalmanSolution` or `MultiBlockRISolution`, while `estimate_ri` performs warm-started Kalman MLE (`method = :mle`) or adaptive Bayesian RWMH (`method = :bayes`) over capacity or shadow cost with a boundary-mixture ``\tfrac{1}{2}\chi^2(0) + \tfrac{1}{2}\chi^2(1)`` likelihood-ratio test against FIRE:

```@example ri
beta_theory = implied_cg_slope(sol_luo; horizon=1)
G_luo = sol_luo.K_gain[1, 1]
T_cg = 180
x_s = zeros(T_cg); xb_s = zeros(T_cg)
for t in 2:T_cg
    x_s[t] = 0.9 * x_s[t - 1] + randn(rng)
    xb_s[t] = (1.0 - G_luo) * 0.9 * xb_s[t - 1] + G_luo * x_s[t]
end
cg_res = test_coibion_gorodnichenko(x_s[21:end], 0.9 .* xb_s[20:end-1],
                                    0.81 .* xb_s[19:end-2])
report(cg_res)
```

The estimated slope recovers the theoretical value ``\beta_{\text{CG}} = 1.0`` implied by ``\kappa = 0.5`` bits (`G = 0.5`) and rejects FIRE at conventional significance levels. For discrete-choice rational inattention under the generalized multinomial logit of Matějka & McKay [matejka_mckay2015](@cite), use [`solve_ri_discrete`](@ref), [`test_ri_iia`](@ref), and [`estimate_ri_logit`](@ref) documented on [Ordered & Multinomial Models](@ref ordered_multinomial_page).

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `capacity` | `Union{Nothing,Real}` | `nothing` | Shannon mutual-information bound ``\kappa \ge 0`` (`0.0` and `Inf` allowed; exclusive with `cost`/`omega`). |
| `cost` | `Union{Nothing,Real}` | `nothing` | Marginal shadow information cost ``\omega \ge 0`` on `Shannon` (exclusive with `capacity`). |
| `omega` | `Union{Nothing,Real}` | `nothing` | Marginal shadow information cost on `RationalInattentionProblem` / `MultiBlockRIProblem`. |
| `units` | `Symbol` | `:bits` | Information units (`:bits` or `:nats`, with ``1\text{ bit} = \ln 2\text{ nats}``). |
| `noise` | `Symbol` | `:common` | Signal noise correlation mode (`:common` or `:idiosyncratic`; defaults to `:idiosyncratic` on `StickyInformation` / `NoisyChannel`). |
| `cost_fn` | `AbstractInformationCost` | `ShannonEntropy()` | Information cost functional attached to `Shannon`. |
| `rho_news` | `Real` | `0.8` | Sequence-space news-anticipation decay parameter in ``(-1, 1)`` on `Shannon`. |
| `B_u` | `Union{Nothing,AbstractVecOrMat}` | `nothing` | Control-feedback matrix ``n \times d`` activating Miao–Wu–Young LQG separation. |
| `beta` | `Real` | `1.0` | Discount factor in ``(0, 1]`` on `RationalInattentionProblem`. |
| `method` | `Symbol` | `:water_filling` | `solve_ri_kalman` solver (`:water_filling` or `:logdet_barrier`); on `estimate_ri`, `:mle` (default) or `:bayes`. |
| `tol` | `Real` | `1e-11` | Fixed-point convergence tolerance (`1e-10` on `solve_ri_transition`, `1e-8` on `solve_mw_attention`). |
| `max_iter` | `Int` | `2000` | Maximum iterations (`500` on `solve_ri_transition`, `200` on `solve_mw_attention`). |
| `warm_state` | `Any` | `nothing` | Optional warm start (`SimsKalmanSolution` or `(Sigma_post, Xi[, L_star])`) for `solve_ri_kalman`. |
| `strategic_complementarity` | `Union{Real,AbstractVector}` | `0.85` | Scalar or length-``K`` vector ``r_k \in [0, 1)`` for `MultiBlockRIProblem` / `solve_mw_attention`. |
| `horizon` | `Int` | `40` | Impulse-response horizon on `MultiBlockRIProblem` / `solve_mw_attention` (`1` on `implied_cg_slope`). |
| `n_periods` | `Int` | `100` | Transition path length ``T_{\text{path}}`` for `solve_ri_transition` / `transition`. |
| `omega_path` | `Union{Nothing,Real,AbstractVector}` | `nothing` | Time-varying marginal shadow cost trajectory for `solve_ri_transition`. |
| `capacity_path` | `Union{Nothing,Real,AbstractVector}` | `nothing` | Time-varying capacity trajectory for `solve_ri_transition`. |
| `damping` | `Real` | `0.7` | Relaxation weight in ``(0, 1]`` for safeguarded forward–backward transition updates. |
| `estimate_param` | `Symbol` | `:capacity` | Primary estimated attention parameter on `estimate_ri` (`:capacity` or `:omega`). |
| `cov_type` | `Symbol` | `:hessian` | `estimate_ri` MLE covariance estimator (`:hessian` or `:sandwich`). |
| `hac_lags` | `Union{Symbol,Integer}` | `:auto` | Newey–West Bartlett bandwidth (`:auto` uses Andrews selection; `0` uses HC0) on `test_coibion_gorodnichenko`. |

## Stored Results

| Result Type | Key Fields | Accessors / Verbs |
|---|---|---|
| `SimsKalmanSolution{T}` | `problem`, `Sigma_prior`, `Sigma_post`, `Omega_benefit`, `omega`, `capacity_bits`, `capacity_nats`, `signal_rank`, `Y_signal`, `Sigma_psi`, `K_gain`, `F_policy`, `expected_loss`, `converged`, `iterations`, `method` | `report`, `to_state_space`, `to_abcd`, `irf`, `fevd`, `simulate`, `implied_cg_slope`, `apply_information` |
| `MultiBlockRISolution{T}` | `problem`, `block_names`, `block_capacities`, `total_kappa`, `omega`, `strategic_complementarities`, `units`, `price_irfs`, `output_irfs`, `block_solutions`, `converged`, `iterations` | `report`, `to_state_space`, `to_abcd`, `irf`, `fevd`, `simulate`, `implied_cg_slope`, `apply_information` (also property aliases `kappa_agg`, `kappa_idio`, `agg_price_irf`, `real_output_irf`) |
| `DynamicRISolution{T}` | `problem`, `Sigma_prior_path`, `Sigma_post_path`, `Xi_path`, `K_gain_path`, `Y_path`, `K_path`, `Sigma_psi_path`, `omega_path`, `capacity_bits_path`, `capacity_nats_path`, `signal_rank_path`, `T_path`, `converged`, `residual` | `report`, `simulate` |
| `RIEstimationResult{T}` | `params`, `param_names`, `vcov_mat`, `stderr`, `capacity`, `omega`, `loglik`, `loglik_fullinfo`, `lr_stat`, `lr_pvalue`, `aic`, `bic`, `n_obs`, `solution`, `draws`, `acceptance_rate`, `converged`, `manifest` | `report`, `coef`, `coefnames`, `vcov`, `stderror`, `confint`, `loglikelihood`, `aic`, `bic`, `nobs`, `dof`, `dof_residual` |
| `CGTestResult{T}` | `alpha`, `se_alpha`, `beta_cg`, `se_cg`, `t_stat`, `pvalue`, `n_obs`, `hac_lags`, `implied_gain`, `implied_capacity` | `report`, `pvalue`, `nobs`, `dof`, `dof_residual` |

## Methods & Formulas

- **Whitened water-filling & barrier duality**: Given ``\Sigma_{\text{prior}} = A \Sigma_{\text{post}} A' + B B'`` and ``\Omega_{\text{eff}} = \Omega_{\text{base}} + \beta A' \Xi A``, eigendecompose ``\Sigma_{\text{prior}}^{1/2} \Omega_{\text{eff}} \Sigma_{\text{prior}}^{1/2} = U \operatorname{diag}(d_1, \dots, d_n) U'``. Mode ``i`` receives positive attention iff ``2 d_i > \omega``, reducing posterior variance by factor ``\min(1, \omega / (2 d_i))`` and fixing endogenous signal rank ``r_s = \#\{i : 2 d_i > \omega\}`` [miao_wu_young2022](@cite). Anderson acceleration converges the coupled ``(\Sigma_{\text{post}}, \Xi)`` map; capacity mode brackets and solves ``\mathcal{I}(\omega) = \kappa`` by Brent's method, with exact closed-form fast paths for ``n = 1``, ``\kappa \in \{0, \infty\}``, and ``\omega \in \{0, \infty\}``. Passing `method = :logdet_barrier` optimizes the Cholesky precision parameterization via L-BFGS as an independent cross-check.
- **LQG separation principle**: When ``B_u \neq 0`` or general ``(Q_x, N_{xu}, R_u)`` is provided, solving the control DARE yields ``F_{\text{LQR}}`` and ``M_{\text{eff}} = R_u + \beta B_u' P B_u``, reducing attention allocation to the equivalent tracking benefit ``\Omega_{\text{base}} = F_{\text{LQR}}' M_{\text{eff}} F_{\text{LQR}}`` while preserving closed-loop stability of ``A + B_u F_{\text{LQR}}``.
- **Multi-block GE fixed point**: For ``K \ge 2`` blocks, each block with ``r_k > 0`` augments its state with lag registers for all ``m_k`` shocks; an inner Brent loop equates marginal value ``\omega`` across blocks so ``\sum_k \kappa_k(\omega) = \kappa``, nested inside an Anderson-accelerated outer fixed point over consensus price paths [mackowiak_wiederholt2009](@cite).
- **Diagnostics & error conditions**: `RationalInattentionProblem` and `solve_ri_kalman` throw `ArgumentError` if both or neither of `capacity` and `omega` are supplied, if an unstable mode of ``A`` is undetectable through ``\Omega_{\text{base}}``, or if ``\kappa \le \sum_{|\lambda_i(A)| > 1} \ln |\lambda_i(A)|`` (Sims rate-distortion stabilizability bound). Invalid `@information` declarations or unstable LQR feedback inside `extract_lqg_ri` throw `SpecificationError` or `DSGESolveError`.

## References

- Afrouzi & Yang (2021): [afrouzi_yang2021](@cite)
- Coibion & Gorodnichenko (2015): [coibion_gorodnichenko2015](@cite)
- Gabaix (2020): [gabaix2020](@cite)
- Luo (2008): [luo2008](@cite)
- Maćkowiak & Wiederholt (2009): [mackowiak_wiederholt2009](@cite)
- Maćkowiak & Wiederholt (2015): [mackowiak_wiederholt2015](@cite)
- Mankiw & Reis (2002): [mankiw_reis2002](@cite)
- Matějka & McKay (2015): [matejka_mckay2015](@cite)
- Miao, Wu & Young (2022): [miao_wu_young2022](@cite)
- Sims (2003): [sims2003](@cite)

**See also:** [Structural DSL Overview](@ref dsl_overview), [Perturbation Solvers](@ref solvers_perturbation), [Heterogeneous Agents & Sequence-Space Jacobians](@ref heterogeneous_agents), [Structural Estimation](@ref structural_estimation), [Policy Counterfactuals & Optimal Perturbations](@ref policy_counterfactuals), [Extending Blocks & Traits](@ref extending_blocks).

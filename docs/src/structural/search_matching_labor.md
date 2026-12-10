# [Labor Search Economies](@id search_matching_labor)

Search-and-matching frictions explain involuntary equilibrium unemployment, job-finding cyclicality, and precautionary saving amplification across representative-agent and heterogeneous-agent business-cycle economies [shimer2005, christiano_eichenbaum_trabandt2016, ravn_sterk2017](@cite). **MacroEconometricModels.jl** provides a modular library of Diamond–Mortensen–Pissarides (DMP) and New Keynesian search-and-matching (NK-SAM) `EquationBlock` constructors—spanning Cobb–Douglas and Den Haan–Ramey–Watson matching, exogenous or endogenous separation, free-entry job creation with optional vacancy zero-lower-bound complementarity, and swappable wage-setting rules—alongside general endogenous aggregate-driven Markov processes (`AbstractEndogenousProcess`, `TwoStateEmployment`, `MarkovTransition`) and fake-news sequence-space Jacobians for `HANK-SAM` economies (`EndogenousMarkovHAAgentBlock`).

```@setup sam_doc
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)
```

## Syntax

```julia
# Modular DMP / NK-SAM EquationBlock builders
m_cd  = cobb_douglas_matching_block(; mu=1.355, alpha_m=0.72, name=:matching, dag_ports=false)
m_drw = drw_matching_block(; nu=1.27, name=:matching, dag_ports=false)
flow  = dmp_labor_flow_block(; s_bar=0.034, endogenous_separation=false,
                             sep_elasticity=1.5, name=:labor_flow, dag_ports=false)
jc    = dmp_job_creation_block(; kappa_v=0.213, beta=0.99, vacancy_zlb=false,
                               use_sdf=false, name=:job_creation, dag_ports=false)

# Swappable wage-setting blocks
w_nash = nash_wage_block(; eta=0.72, b_ui=0.40, kappa_v=0.213, name=:wage, dag_ports=false)
w_hall = hall_wage_norm_block(; gamma_w=0.80, w_norm=nothing, eta=0.50,
                              b_ui=0.40, kappa_v=0.213, name=:wage, dag_ports=false)
w_gt   = gertler_trigari_wage_block(; lambda_w=0.75, eta=0.50, b_ui=0.70,
                                    beta=0.99, s_bar=0.034, kappa_v=0.213,
                                    name=:wage, dag_ports=false)
w_cet  = cet_alternating_offer_wage_block(; gamma_ao=0.04, delta_ao=0.05,
                                          b_ui=0.70, beta=0.99, name=:wage, dag_ports=false)

# Endogenous aggregate-driven Markov transitions for HANK-SAM
proc2 = TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034,
                           u_income=0.4, e_income=1.0, rematch=false)
procN = MarkovTransition(states, transition_fn; inputs=Symbol[:f, :s],
                         default_inputs=Dict(:f => 0.45, :s => 0.034))
Pi    = evaluate_transition(proc2, Dict(:f => 0.40, :s => 0.04))

# Matching probability bounds diagnostic
chk   = check_matching_probabilities(f_path, q_path; warn=true)

# Canonical DMP, NK-SAM, and HANK-SAM presets
e_sh  = Presets.dmp_shimer_2005(; eta=0.72, b_ui=0.40, matching=:cobb_douglas)
e_hm  = Presets.dmp_hagedorn_manovskii_2008(; eta=0.052, b_ui=0.955, matching=:drw)
e_cet = Presets.cet_2016_sam(; gamma_ao=0.04, delta_ao=0.05, b_ui=0.88)
e_gkn = Presets.hank_sam_gkn(; endogenous_risk=true, n_a=50)
```

## Quick Start

Solve the small-surplus Hagedorn–Manovskii (2008) DMP economy (`Presets.dmp_hagedorn_manovskii_2008`) with Den Haan–Ramey–Watson matching and report the impulse responses of unemployment, vacancies, tightness, and wages to a productivity shock:

```@example sam_doc
e_hm = Presets.dmp_hagedorn_manovskii_2008()
sol_hm = solve(e_hm)
report(irf(sol_hm, 10))
```

Solve the 19-equation Christiano–Eichenbaum–Trabandt (2016) New Keynesian search-and-matching economy with alternating-offer wage bargaining:

```@example sam_doc
e_cet = Presets.cet_2016_sam()
sol_cet = solve(e_cet)
report(sol_cet)
```

## Model Specification

In the modular DMP labor market [shimer2005, den_haan_ramey_watson2000](@cite), unemployed job seekers ``u_t`` and open vacancies ``v_t`` meet via a constant-returns matching function ``m(u_t, v_t)`` defining labor-market tightness ``\theta_t = v_t / u_t``, job-finding rate ``f_t = m_t / u_t``, and vacancy-filling rate ``q_t = m_t / v_t``:

```math
u_t = 1 - (1 - s_t) n_{t-1}, \qquad
n_t = (1 - s_t) n_{t-1} + m_t, \qquad
\kappa_v = q_t J_t, \qquad
J_t = \text{mpl}_t - w_t + \beta (1 - s_{t+1})\, \mathbb{E}_t[J_{t+1}],
```

where:
- ``s_t`` is the job separation probability (constant ``\bar{s}`` or countercyclical endogenous separation via `endogenous_separation=true`),
- ``\kappa_v > 0`` is the per-period vacancy posting cost and ``J_t`` is the firm's asset value of a filled match,
- under Den Haan–Ramey–Watson matching (`drw_matching_block`), ``m_t = u_t v_t (u_t^\nu + v_t^\nu)^{-1/\nu}`` guarantees ``f_t, q_t \in (0, 1)`` globally without clipping discontinuities,
- setting `vacancy_zlb=true` attaches the complementarity condition ``v_t \ge 0 \perp (\kappa_v - q_t J_t)`` for deep-recession vacancy freezes [petrosky_nadeau_zhang2017](@cite).

Wage formation is decoupled into swappable blocks: continuous Nash bargaining [shimer2005, hagedorn_manovskii2008](@cite), sticky real-wage norms [hall2005](@cite), Calvo staggered multi-period Nash bargaining [gertler_trigari2009](@cite), or subgame-perfect alternating-offer bargaining [hall_milgrom2008, christiano_eichenbaum_trabandt2016](@cite).

In heterogeneous-agent search economies (`HANK-SAM`) [gornemann_kuester_nakajima2021, ravn_sterk2017](@cite), idiosyncratic employment transitions depend endogenously on aggregate job-finding and separation rates through [`TwoStateEmployment`](@ref):

```math
\Pi(f_t, s_t) = \begin{pmatrix} 1 - f_t & f_t \\ s_t & 1 - s_t \end{pmatrix},
\qquad
\mathcal{J}_{O, I}^{\text{total}} = \mathcal{J}_{O, I}^{\text{policy}} + \mathcal{J}_{O, I}^{\text{transition}},
```

where:
- ``\Pi(f_t, s_t)`` maps beginning-of-period unemployment and employment states across periods (with optional same-period rematching when `rematch=true`),
- ``\mathcal{J}_{O, I}^{\text{total}}`` is the sequence-space Jacobian of household aggregate output ``O \in \{A, C\}`` with respect to aggregate inputs ``I \in \{r, w, \tau, f, s\}``, incorporating both policy-rule anticipation of future unemployment risk and direct density transitions ``\mathrm{d}\Pi_t``.

## Empirical Usage

### Shimer Volatility Puzzle vs Small-Surplus Amplification

With a large fundamental match surplus (`b_ui = 0.40, eta = 0.72`), [`Presets.dmp_shimer_2005`](@ref) absorbs productivity shocks primarily through wages rather than vacancies. Swapping to [`Presets.dmp_hagedorn_manovskii_2008`](@ref) (`b_ui = 0.955, eta = 0.052`) amplifies tightness and unemployment volatility several-fold under the exact same shock process:

```@example sam_doc
sol_sh = solve(Presets.dmp_shimer_2005())
report(irf(sol_sh, 10))
```

### Precautionary Savings Amplification in HANK-SAM

[`Presets.hank_sam_gkn`](@ref) closes an [`EndogenousMarkovHAAgentBlock`](@ref) household inside an acyclic sequence-space DAG where contractionary monetary shocks reduce aggregate demand and job-finding probability ``f_t``. Solve via [`SSJ`](@ref) to inspect the monetary policy impulse responses:

```@example sam_doc
e_gkn = Presets.hank_sam_gkn(; endogenous_risk=true, n_a=35)
sol_gkn = solve(e_gkn, SSJ(; T_horizon=24, n_reduced=6))
report(irf(sol_gkn, 8))
```

Setting `endogenous_risk=false` freezes the household Markov transition at steady-state ``(f_{\text{ss}}, \bar{s})`` while preserving the exact same deterministic steady state, isolating the precautionary-savings amplification channel cleanly.

## Options

### Matching, Labor-Flow, and Job-Creation Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `mu` | `Real` | `1.355` | Cobb–Douglas matching efficiency scale (`cobb_douglas_matching_block`). |
| `alpha_m` | `Real` | `0.72` | Cobb–Douglas unemployment matching elasticity in `(0, 1)`. |
| `nu` | `Real` | `1.27` | Den Haan–Ramey–Watson matching curvature (`drw_matching_block`). |
| `s_bar` | `Real` | `0.034` | Steady-state job separation probability in `(0, 1)`. |
| `endogenous_separation` | `Bool` | `false` | Enable countercyclical separation ``s_t = \bar{s}\exp(-\epsilon_s (\text{mpl}_t - 1))``. |
| `sep_elasticity` | `Real` | `1.5` | Semi-elasticity of endogenous separation with respect to match productivity. |
| `kappa_v` | `Real` | `0.213` | Per-period vacancy posting cost (`dmp_job_creation_block`). |
| `vacancy_zlb` | `Bool` | `false` | Attach non-negativity complementarity `(v[t] >= 0) ⟂ :free_entry`. |
| `use_sdf` | `Bool` | `false` | Discount future match values by time-varying `sdf[t + 1]` instead of constant `beta`. |
| `dag_ports` | `Bool` | `false` | Expose acyclic DAG `@inputs`/`@outputs` ports for sequence-space composition. |

### Wage-Block and Endogenous-Markov Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `eta` | `Real` | `0.72` | Worker Nash bargaining share in `nash_wage_block` (`0.50` in `hall_wage_norm_block` and `gertler_trigari_wage_block`). |
| `gamma_w` | `Real` | `0.80` | Sticky wage-norm weight in `hall_wage_norm_block`. |
| `lambda_w` | `Real` | `0.75` | Calvo non-renegotiation probability in `gertler_trigari_wage_block`. |
| `gamma_ao` | `Real` | `0.04` | Firm per-round counteroffer delay cost in `cet_alternating_offer_wage_block`. |
| `delta_ao` | `Real` | `0.05` | Per-round exogenous bargaining breakdown probability in `cet_alternating_offer_wage_block`. |
| `find` | `Symbol` | `:f` | Job-finding input port symbol in `TwoStateEmployment`. |
| `sep` | `Symbol` | `:s` | Separation input port symbol in `TwoStateEmployment`. |
| `f_ss` | `Real` | `0.45` | Steady-state job-finding probability in `TwoStateEmployment`. |
| `s_ss` | `Real` | `0.034` | Steady-state separation probability in `TwoStateEmployment`. |
| `rematch` | `Bool` | `false` | Allow newly separated workers to rematch within the same period. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `TwoStateEmployment{T}` | `find_sym`, `sep_sym`, `f_ss`, `s_ss`, `u_income`, `e_income`, `rematch` | `evaluate_transition`, `discretize_process` |
| `MarkovTransition{T,F}` | `states`, `inputs`, `transition_fn`, `default_inputs` | `evaluate_transition`, `discretize_process` |
| `EndogenousMarkovHAAgentBlock{T,P,I}` | `name`, `inputs`, `outputs`, `individual`, `grid`, `process`, `params`, `information`, `dx` | `block_steady_state`, `block_transition`, `block_jacobian`, `solve(..., SSJ())` |

## Methodology

### Endogenous-Transition Fake-News SSJ Algorithm

Standard sequence-space Jacobians hold the idiosyncratic Markov matrix ``\Pi`` constant and differentiate only policy rules [auclert_etal2021](@cite). For [`EndogenousMarkovHAAgentBlock`](@ref), a date-``s`` perturbation to an aggregate transition input ``I_s`` (such as job-finding probability ``f_s``) affects both backward Euler expectations (through ``\Pi_{t+1}`` in the household's EGM continuation value) and the forward Young-lottery density step at date ``s`` (through ``\mathrm{d}\Pi_s = (\Pi(I_{\text{ss}} + \epsilon) - \Pi(I_{\text{ss}} - \epsilon)) / (2\epsilon)``). The fast-path fake-news kernel evaluates both channels in a single backward sweep and forward expectation-vector recursion, reducing ``T \times T`` Jacobian construction from ``O(T^2)`` to ``O(T)`` while matching nonlinear finite-difference MIT transitions to ``< 10^{-7}``.

### Error Diagnostics

- **`ArgumentError`**: raised if matching or separation parameters lie outside their admissible open intervals (`alpha_m`, `s_bar`, `eta`, `f_ss`, `s_ss`, `delta_ao` in `(0, 1)`, `mu`, `nu`, `kappa_v` strictly positive), or if a custom `MarkovTransition` returns negative or zero-sum rows.
- **`DimensionMismatch`**: raised when `MarkovTransition`'s `transition_fn` returns a matrix whose size does not match `length(states) × length(states)`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Occasionally Binding Constraints](@ref occbin), [Custom Model Extensions](@ref extending_blocks), [Structural Macroeconomics API](@ref api_structural).

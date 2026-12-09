# [Macro DSL & Economy Architecture](@id dsl_overview)

The structural modeling language in **MacroEconometricModels.jl** expresses representative-agent, heterogeneous-agent, continuous-time, overlapping-generations, and limited-information economies inside one domain-agnostic native-Julia grammar (`@block`, `@model`, `@agent`, `Economy`). Every declaration lowers deterministically into closure-free pure-data intermediate representation (`EconomyIR`), passes through composable compiler transforms, and evaluates via zero-`eval`, `ForwardDiff.Dual`-compatible bytecode kernels (`TapeKernel`).

## Syntax

All structural macros accept standard Julia `begin ... end` blocks with hygienic sub-directives parsed inside the enclosing macro so they never collide with external packages:

```ebnf
block_decl   ::= "@block" [Ident] "begin" block_dir* "end"
model_decl   ::= "@model" [Ident] ["linear=" BoolLit] "begin" block_dir* "end"
agent_decl   ::= "@agent" Ident "begin" agent_dir* "end"
economy_call ::= "Economy(" block_expr ("," block_expr)* [";" econ_kw*] ")"

block_dir    ::= "@inputs" sym_list
               | "@outputs" sym_list
               | "@parameters" param_stmt+
               | "@variables" var_stmt+
               | "@shocks" shock_stmt+
               | "@information" info_stmt+
               | "@equations" eq_stmt+
               | "@optimize" "begin" opt_dir+ "end"
               | "@steady_state" ss_stmt+
               | "@calibrate" cal_stmt+
               | "@constraints" con_stmt+

param_stmt   ::= Ident "=" Expr ["∈" "(" Expr "," Expr ")"]
               | Ident ":=" Expr
var_stmt     ::= Ident | "@var" Ident [domain_op Expr] ["scale=" ScaleSym] ["init=" Expr]
shock_stmt   ::= Ident | Ident "~" "Normal(0," Expr ")" | "corr(" Ident "," Ident ")" "=" Expr
eq_stmt      ::= [":" Ident "=>"] Expr "=" Expr
con_stmt     ::= [":" Ident "=>"] "(" Expr ineq_op Expr ")" "⟂" ":" Ident
               | [":" Ident "=>"] Expr ineq_op Expr
cal_stmt     ::= Expr "=" Expr "=>" Ident
ss_stmt      ::= ["local"] Ident "=" Expr
opt_dir      ::= "@objective" "discount=" Expr "flow=" Expr
               | "@choose" sym_list
               | "@subject_to" "begin" (eq_stmt | con_stmt)+ "end"
               | "@information" (":" Ident | [":" Ident "=>"] info_ctor)

agent_dir    ::= "@time" ("discrete" | "continuous" | "infinite" | "finite" | "ages=" Range)+
               | "@inputs" sym_list | "@outputs" sym_list | "@parameters" param_stmt+
               | "@states" ("@state" Ident "∈" "[" Expr "," Expr "]" ["grid=" Expr] ["n=" Int]
                          | "@discrete" Ident "∈" "(" sym_list ")" ["absorbing=" Expr] ["taste_scale=" Real])+
               | "@shocks" (Ident "~" process_ctor | Ident)+
               | "@controls" sym_list | "@objective" "discount=" Expr "flow=" Expr
               | ("@transition" | "@drift") (Ident "'" "=" Expr | "∂(" Ident ")" "=" Expr)+
               | "@terminal" Expr | "@demographics" (Ident "=" Expr)+
               | "@constraints" con_stmt+ | "@aggregate" (Ident (":=" | "=") "∫(" Expr ")")+
               | "@information" info_stmt+

expect_expr  ::= "𝔼[" Expr "]"
               | "𝔼[" Expr "|" ("t" | "t -" Int | "(t -" Int ")") "]"
               | "𝔼[" Expr "|" ":" Ident ["," ("t -" Int)] ["," mode_sym] "]"
               | "𝔼[" Expr "|" Ident "[" ("t" | "t -" Int) "]" ["," mode_sym] "]"
mode_sym     ::= ":default" | ":consensus" | ":individual"
time_ref     ::= Ident "[" ("t" | "t +" Int | "t -" Int) "]"
```

Compiled flat equilibrium models represent the canonical nonlinear rational-expectations system:

```math
\mathbb{E}_t \!\left[\, F(y_{t-1}, y_t, y_{t+1}, \varepsilon_t;\, \theta) \,\right] = 0, \qquad \varepsilon_t \sim \mathcal{N}\!\left(0,\, \Sigma_\varepsilon(\theta)\right)
```

where:
- ``y_t \in \mathbb{R}^{n_y}`` is the endogenous variable vector after compiler augmentation (original variables plus any lifted expectations, deep lags/leads, news states, and Lagrange multipliers),
- ``\varepsilon_t \in \mathbb{R}^{n_\varepsilon}`` is the exogenous shock vector with parameterized covariance ``\Sigma_\varepsilon(\theta) = L_\varepsilon(\theta) L_\varepsilon(\theta)'``,
- ``\theta = (\theta_{\text{free}},\, \theta_{\text{derived}}(\theta_{\text{free}}))`` is the parameter vector combining free parameters and topologically ordered `:=` derived parameters,
- ``F(\cdot)`` is the exact vector of equation residuals ``\text{lhs} - \text{rhs}`` compiled without `Core.eval`.

**Hygiene guarantees.** Sub-directives are parsed syntactically inside `@block`, `@model`, and `@agent`, preventing macro-name collisions with external packages. Caller-scope variables are never silently captured inside equations: every identifier must be declared in `@parameters`, `@variables`, `@shocks`, or `@inputs`/`@outputs`. Only Unicode `𝔼[...]` (`\bbE`) denotes conditional expectation; ASCII `E` remains completely free as an ordinary variable identifier (e.g., employment `E[t]`, endowment, or energy).

## Declarations

### Blocks, Models & Economy DAG Composition

- **`@block Name begin ... end`** constructs a reusable `EquationBlock` wrapping `BlockIR`. Declare aggregate ports via `@inputs` and `@outputs` so blocks compose into larger economies. For programmatic or loop-generated multi-sector models (``i = 1, \dots, N``), construct the identical Tier 1 representation directly via `EquationBlock(name; inputs, outputs, params, variables, shocks, information, equations, constraints, steady_state, calibrations, optimize)`.
- **`@model Name [linear=true] begin ... end`** is shorthand for a single-block representative-agent `Economy` compiled immediately (`compile_now=true`). Passing `linear=true` marks a pre-linearized deviation system whose constant intercepts are preserved in ``C`` during `linearize` and whose default steady state is identically zero.
- **`Economy(blocks...; name, params, variables, shocks, shock_correlations, info, calibrate, constraints, steady_state, metadata, compile_now)`** assembles any mixture of `EquationBlock`s, `AgentBlock`s, and external user-defined `AbstractBlock` subtypes.
- **DAG validation & ordering.** `validate_block_dag(blocks)` enforces unique block names, unique output producers across blocks, absence of self-loops, and graph acyclicity using deterministic Kahn topological sorting with declaration-order tie-breaking. For lower-level `AbstractSSJBlock` (`SimpleBlock`, `HetBlock`) sequence-space models, `combine_blocks(blocks...; name, ss_tol)` performs the analogous topological assembly into `SSJModel` [auclert_etal2021](@cite).

### Parameters, Variables, Shocks & Information

- **`@parameters`** declares free parameters (`β = 0.99`), domain-bounded parameters (`α = 0.36 ∈ (0, 1)` or `in (0, 1)`), and derived parameter DAG definitions (`r_ss := 1 / β - 1 + δ`, `ky_ss := α / r_ss`). Derived expressions are topologically sorted at compile time and evaluated through `ForwardDiff.Dual` so parameter Jacobians and steady-state sensitivities apply the exact chain rule.
- **`@variables`** declares endogenous variables as bare names (`y, π_inf, i_nom`) or annotated declarations `@var Y > 0 scale=:log init=1.0`. Domain bounds accept `>`, `>=`, `<`, `<=`, and `∈ (lb, ub)`. Setting `scale=:log` instructs the compiler to perform automatic log-level substitution ``x_t \mapsto \exp(\tilde{x}_t)`` across equations, constraints, and calibrations while keeping analytical `@steady_state` assignments in natural levels.
- **`@shocks`** declares unit-variance shocks (`ε`), parameterized normal shocks (`ε_a ~ Normal(0, σ_a)` linking `std_param`), and pairwise correlations (`corr(ε1, ε2) = ρ12` or `(:ε1, :ε2) => ρ12`). `shock_covariance(econ)` builds ``\Sigma_\varepsilon(\theta)`` and its Cholesky (or symmetric PSD) square-root factor ``L_\varepsilon`` propagated into `linearize`, perturbation risk adjustments, simulations, and moments.
- **`@information`** attaches pure-data `AbstractInformationStructure` declarations: `FullInformation()`, `Shannon(capacity=κ, units=:bits)` or `Shannon(cost=ω, units=:nats)` [sims2003](@cite), `StickyInformation(λ)` [mankiw_reis2002](@cite), `CognitiveDiscounting(m)` [gabaix2020](@cite), and `NoisyChannel(H, Sigma_v)` or `NoisyChannel(precision=τ)`. Named channels use `:firms => Shannon(capacity=κ)` or multi-block shared-capacity blocks (`@information :firms begin channel = Shannon(capacity=κ); noise = :idiosyncratic; discount = β; :agg => track(x_a[t], weight=1.0); :idio => track(x_i[t], weight=1.0); end`) [mackowiak_wiederholt2009](@cite). Information parameters are always partitioned into ``\theta_{\text{dyn}}`` so deterministic steady states remain invariant.

### Equations, Expectations, Optimization & Constraints

- **`@equations`** specifies structural identities as `:label => lhs = rhs` (unlabeled equations receive deterministic `:eq_1`, `:eq_2`, ... labels). Endogenous variables accept integer offsets `x[t]`, `x[t+k]`, and `x[t-k]`; exogenous shocks accept `ε[t]` and lagged news shocks `ε[t-k]` (`k >= 1`), rejecting positive shock leads `ε[t+k]`.
- **Explicit `𝔼[...]` forms.** All conditional-expectation forms parse cleanly to `ExpectationNode(info, vintage, mode)` inside `SymExpr` (including unparenthesized `| t - k`, where Julia parses `|` and `-` at equal precedence):

| Syntax | Parsed `ExpectationNode` | Lowering Behavior |
|---|---|---|
| `𝔼[x[t+1]]` | `(:full, 0, :default)` | Implicit outer FIRE expectation unwrapped in linear context |
| `𝔼[p[t] \| t - 2]` or `𝔼[p[t] \| (t - 2)]` | `(:full, -2, :default)` | Law of Iterated Expectations auxiliary chain (`__exp_lag_*`) |
| `𝔼[π[t+1] \| :firms]` | `(:firms, 0, :default)` | Channel expectation auxiliary (`__info_exp_firms_*`), mode from `noise` |
| `𝔼[π[t+1] \| firms[t-1]]` or `𝔼[π[t+1] \| :firms, t - 1]` | `(:firms, -1, :default)` | Lagged channel expectation auxiliary chain |
| `𝔼[π[t+1] \| :firms, :individual]` / `:consensus` | `(:firms, 0, :individual)` / `:consensus` | Explicit cross-sectional noise aggregation override |
| `𝔼[V[t+1]^(1 - γ)]^(1 / (1 - γ))` | Nested `(:full, 0, :default)` | Lifted into `__exp_lift_*` for exact order 2–3 Epstein–Zin perturbation |
| `E[t] + E[t+1]` | Ordinary `:var` nodes | ASCII `E` is never an expectation operator |

- **`@optimize`** declares an intertemporal optimization problem via `@objective discount=β flow=...`, `@choose C, L, K`, `@subject_to` (equality constraints generating multipliers `λ_<label>` and intertemporal Euler FOCs, plus box/inequality constraints forwarded to `@constraints`), and optional `@information Shannon(...)`. Without `@information`, `OptimizeFOCPass` derives exact symbolic FOCs via `sym_diff`, matching hand-derived Euler equations across steady states, perturbation orders 1–3, perfect foresight, and direct Bellman `vfi_solver` (which compiles `flow`, `discount`, controls, and non-FOC transitions directly without deleting Euler equations). With `@information Shannon(...)`, `extract_lqg_ri` extracts exact `ForwardDiff` LQG matrices and applies the Miao–Wu–Young control DARE separation when ``B_u \neq 0`` [miao_wu_young2022](@cite).
- **`@steady_state`, `@calibrate`, and `@constraints`**:
  - `@steady_state` supplies closed-form steady-state expressions (with optional `local tmp = ...` intermediates) in natural user levels; `steady_state(econ)` always validates residuals against `SS_RESIDUAL_TOL` and throws `DSGESolveError` if the formula violates equilibrium.
  - `@calibrate` declares steady-state parameter targets (`K / Y = 10.0 => β`, `L = 1 / 3 => χ`) solved jointly with endogenous steady-state variables via exact `ForwardDiff` Dogleg trust-region.
  - `@constraints` unifies box bounds (`b[t] <= D_max`), nonlinear inequalities (`b[t] <= m * x[t]`), and complementarity conditions (`:zlb => (i_nom[t] >= i_min) ⟂ :taylor`) across constrained `steady_state`, deterministic `transition`, `occbin_solve` [guerrieri_iacoviello2015](@cite), and `vfi_solver`.

### Heterogeneous Agents & Orthogonal Empirical Layer

- **`@agent Name begin ... end`** lowers to `AgentBlock` (`AgentBlockIR`) across one-asset and two-asset discrete HA, continuous-time HJB–KFE [achdou_etal2022](@cite), finite-age life-cycle OLG, discrete-continuous choice (DCEGM) [iskhakov_etal2017](@cite), and non-convex firm/intermediary populations. Orthogonal directives declare `@time` (`discrete`/`continuous`, `infinite`/`finite`/`ages=1:J`), `@states` (`@state a ∈ [lb, ub] grid=... n=...` with `DoubleExpGrid`, `GeometricGrid`, `UniformGrid`, `PowerGrid`; `@discrete d ∈ (:work, :retire) absorbing=... taste_scale=...`), `@shocks` (`Rouwenhorst` [rouwenhorst1995](@cite), `Tauchen` [tauchen1986](@cite), `PoissonJump`, `DiscreteMarkov`, `Uniform`), `@controls`, `@objective`, `@transition` (`a' = ...`) or `@drift` (`∂(a) = ...`), `@terminal`, `@demographics`, `@constraints`, `@aggregate` (`A := ∫(a)`), and `@information`.
- **Empirical separation.** Structural `Economy` definitions contain zero data, prefilters, observation equations, or priors. Measurement equations live in `@observe` (`ObservationModel`), priors live in `@priors` (`PriorSpec`), and `EstimationProblem` binds them without mutating or recompiling `econ`:

```julia
obs = @observe USMacro begin
    @parameters mu_y = 0.4, sigma_me = 0.01
    dy_obs[t]     ~ 100 * (y[t] - y[t-1]) + mu_y + Normal(0, sigma_me)
    pi_exp_obs[t] ~ 𝔼[π_inf[t+1] | :firms] + Normal(0, 0.05)
end

pri = @priors begin
    ρ_a ~ BetaMS(0.7, 0.1)
    φ_π ~ NormalMS(1.5, 0.25) ∈ (1.01, 5.0)
end

prob = EstimationProblem(econ, obs, data; priors=pri)
```

## Pipeline & Lowering Contract

Compilation separates specification from execution across three deterministic tiers:

1. **Tier 1 (Pure-Data IR).** `SymExpr`, `ExpectationNode`, `ParameterDecl`, `VariableDecl`, `ShockDecl`, `InformationDecl`, `EquationIR`, `ConstraintIR`, `CalibrationTargetIR`, `OptimizeIR`, `AgentStateDecl`, `BlockIR`, `AgentBlockIR`, and `EconomyIR` are immutable, closure-free structs that round-trip losslessly through JLD2.
2. **Tier 2 (Ordered `AbstractIRPass` Pipeline).** `compile(ir; passes=default_passes(ir))` runs six deterministic passes in strict order:

| Stage | Pass | Contract & Outputs |
|---|---|---|
| 1 | `ScopePortCheckPass` | Merges blocks, runs `validate_block_dag`, resolves `:var`/`:shock`/`:param` nodes, rejects undeclared symbols, unindexed variables, positive shock leads, and unknown channels |
| 2 | `OptimizeFOCPass` | Applies pure-Julia `sym_diff` to the `OptimizeIR` Lagrangian to emit `foc_<choice>` equations and `λ_<label>` multipliers while forwarding inequality constraints |
| 3 | `ExpectationLiftPass` | Unwraps outer linear FIRE `𝔼[...]`, lifts nested nonlinear leads (`__exp_lift_*`), expands lagged FIRE chains (`__exp_lag_*`), and registers channel expectations (`__info_exp_*`) |
| 4 | `LogScaleTransformPass` | Substitutes `x[t+k] -> exp(x[t+k])` for `scale=:log` variables across equations, constraints, and calibrations while preserving natural-level `@steady_state` overrides |
| 5 | `CanonicalLagLeadPass` | Augments deep lags (`__lag_*`), deep leads (`__lead_*`), and lagged news shocks (`__news_*`) in declaration order (hash-seed invariant), marking each `auxiliary=true` |
| 6 | `DependencyAndSparsityPass` | Topologically sorts `:=` derived parameters into `derived_kernel`, extracts static `StructuralSparsity` (`S_lag`, `S_cur`, `S_lead`, `S_shock`, `S_param`, `S_ss`) + Tarjan SCC `ss_scc_blocks`, and builds `ParameterPartition` ``(\theta_{\text{ss}} \mid \theta_{\text{dyn}} \mid \theta_{\text{shock}} \mid \theta_{\text{obs}})`` |

3. **Tier 3 (Zero-`eval` Kernels & `CompiledEconomy`).** Lowered residuals compile via `compile_tape` (with compile-time common subexpression elimination) into a flat `TapeKernel` of `isbits` `TapeOp` instructions (or user-provided `PackedKernel`), stored on `CompiledEconomy{K}`.

| Compiled Artifact / Verb | Purpose |
|---|---|
| `ce.kernel`, `ce.derived_kernel` | Flat `TapeKernel` evaluators for residuals and `:=` derived parameters (zero `Core.eval`, zero `Dict` lookups) |
| `ce.partition` (`ParameterPartition`) | Orthogonal free-parameter partition `(ss, dyn, shock, obs)` plus `derived_order` |
| `ce.sparsity` (`StructuralSparsity`) | Compile-time incidence matrices `(S_lag, S_cur, S_lead, S_shock, S_param, S_ss)` and Tarjan `ss_scc_blocks` |
| `residual!`, `residual` | `Float32`, `Float64`, and `ForwardDiff.Dual`-safe residual evaluation |
| `kernel_jacobians`, `kernel_hessian` | Exact single-pass `ForwardDiff` first- and second-order derivatives through `:=` chains |
| `steady_state_sensitivity` | Exact Implicit Function Theorem sensitivity ``\partial y_{\text{ss}} / \partial \theta_{\text{free}}`` |

These kernels feed local perturbation (`Perturbation`, `linearize`) [sims2002, klein2000, schmitt_grohe_uribe2004](@cite), global projection/iteration (`Projection`, `PFI`, `VFI`), deterministic transitions (`transition`, `occbin_solve`), LQG rational inattention (`RationalInattention`), and sequence-space (`SSJ`) [auclert_etal2021](@cite) solvers.

### Open Capability Traits

Every `AbstractBlock` advertises solver compatibility through `block_capabilities(blk)` returning a tuple of `AbstractBlockCapability` traits, queried via `has_capability(blk, Trait)`:

| Capability Trait | Meaning & Solver Gate |
|---|---|
| `HasFlatResiduals` | Exposes flat algebraic residual system `F(y_lag, y_t, y_lead, ε, θ) = 0` (`EquationBlock`) |
| `HasPerturbation` | Supports local rational-expectations perturbation (`Perturbation(order=1..3)`) |
| `HasGlobalVFI` | Supports global value-function / policy-function iteration (`VFI`, `HowardVFI`) |
| `HasFakeNewsSSJ` | Supports fast fake-news sequence-space Jacobians (`SSJ`) |
| `HasMitSSJ` | Supports MIT-shock sequence-space Jacobians (`SSJ`, `economy_ssj_jacobian`) |
| `HasMITTransition` | Supports deterministic perfect-foresight / MIT transition paths (`transition`) |
| `HasReiter` / `HasWinberry` | Supports Reiter / Winberry cross-sectional distribution projection (`Reiter`) |
| `HasInformationFriction` / `HasRationalInattention` | Carries a non-FIRE `AbstractInformationStructure` or `Shannon` RI channel |

Solvers enforce these traits strictly: for example, calling `solve(econ, SSJ())` on a block that lacks `HasFakeNewsSSJ`, `HasMitSSJ`, and `HasFlatResiduals` (such as a discrete-choice agent block with kinks) throws `SpecificationError` directing the caller to `steady_state(econ)` or `transition(econ, shock_path)`.

## Diagnostics & Example

The structural compiler separates structural mistakes from numerical equilibrium failures using two typed `MacroModelError` subtypes:

- **`SpecificationError(msg; context)`** — raised at compile or dispatch time for malformed DSL syntax, undeclared identifiers, unindexed dynamic variables, positive shock leads, duplicate output ports, cyclic block or `:=` derived-parameter DAGs, equation/variable count mismatches, or solver-capability incompatibilities. Never swallowed by sampling loops.
- **`DSGESolveError(msg)`** — raised at solve time when an analytical `@steady_state` fails equilibrium validation (`‖F‖∞ > SS_RESIDUAL_TOL`), steady-state root finding fails to converge, or a linear rational-expectations system exhibits Blanchard–Kahn indeterminacy or non-existence [blanchard_kahn1980](@cite). Treated as zero-mass per-draw rejections during Bayesian estimation.

```@setup dsl
using MacroEconometricModels, Random
rng = Xoshiro(42)
```

Define a log-scaled real business cycle economy with `@model`, derived parameters (`:=`), domain bounds, `Normal(0, σ_a)` shock scaling, explicit `𝔼[...]`, and an analytical `@steady_state`, then verify its compiled parameter partition and steady-state residual norm:

```@example dsl
rbc = @model CanonicalRBC begin
    @parameters begin
        α = 0.36 ∈ (0, 1)
        β = 0.99 ∈ (0, 1)
        δ = 0.025
        ρ = 0.95
        σ_a = 0.01
        r_ss := 1 / β - 1 + δ
        ky_ss := α / r_ss
    end
    @variables begin
        @var Y > 0 scale=:log
        @var C > 0 scale=:log
        @var K > 0 scale=:log
        @var A > 0 scale=:log
    end
    @shocks ε_a ~ Normal(0, σ_a)
    @equations begin
        :prod  => Y[t] = A[t] * K[t-1]^α
        :res   => C[t] + K[t] = Y[t] + (1 - δ) * K[t-1]
        :euler => 1 / C[t] = β * 𝔼[(1 / C[t+1]) * (α * A[t+1] * K[t]^(α - 1) + 1 - δ)]
        :tfp   => log(A[t]) = ρ * log(A[t-1]) + ε_a[t]
    end
    @steady_state begin
        A = 1.0
        K = ky_ss^(1 / (1 - α))
        Y = K^α
        C = Y - δ * K
    end
end

ce = compile(rbc)
ss = steady_state(rbc)
(ss_params = ce.partition.ss,
 dyn_params = ce.partition.dyn,
 shock_params = ce.partition.shock,
 derived = ce.partition.derived_order,
 K_ss = round(ss.original[3]; digits=3),
 residual_norm = round(ss.residual_norm; sigdigits=2))
```

Solve the compiled `Economy` to first order and render its formatted solution summary via `report`:

```@example dsl
sol = solve(rbc; ss=ss)
report(sol)
```

Assemble reusable `@block` components into a multi-block `Economy`, verify deterministic DAG ordering with `validate_block_dag`, query capability traits via `has_capability`, evaluate `economy_steady_state`, and confirm that cyclic block graphs raise `SpecificationError`:

```@example dsl
firms = @block Firms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.025
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t-1]^(alpha - 1) - delta
        :w => w[t] = (1 - alpha) * Z[t] * K[t-1]^alpha
        :Y => Y[t] = Z[t] * K[t-1]^alpha
    end
end

clearing = @block Clearing begin
    @inputs Y, C, K
    @outputs mkt
    @parameters delta = 0.025
    @equations begin
        :mkt => mkt[t] = Y[t] - C[t] - delta * K[t]
    end
end

dag_econ = Economy(firms, clearing; name=:two_block_dag)
dag_ss = economy_steady_state(dag_econ; exogenous=Dict(:K => 30.0, :Z => 1.0, :C => 2.65))

bad_a = @block CycA begin
    @inputs x
    @outputs y
    @equations y[t] = x[t]
end
bad_b = @block CycB begin
    @inputs y
    @outputs x
    @equations x[t] = y[t]
end
cycle_rejected = try
    Economy(bad_a, bad_b)
    false
catch e
    e isa SpecificationError
end

(dag_order = validate_block_dag(dag_econ.blocks),
 has_pert = has_capability(firms, HasPerturbation),
 dag_Y = round(dag_ss[:Y]; digits=3),
 cycle_rejected = cycle_rejected)
```

## References

- [achdou_etal2022](@cite) — Continuous-time HJB–KFE heterogeneous-agent macroeconomics.
- [auclert_etal2021](@cite) — Sequence-space Jacobian DAG composition and general-equilibrium linear dynamics.
- [blanchard_kahn1980](@cite) — Determinacy and saddle-path existence conditions for linear rational expectations.
- [gabaix2020](@cite) — Behavioral New Keynesian cognitive discounting structure.
- [guerrieri_iacoviello2015](@cite) — Piecewise-linear occasionally binding complementarity constraints.
- [iskhakov_etal2017](@cite) — Discrete-continuous endogenous grid method for non-convex agent problems.
- [klein2000](@cite) — Generalized Schur decomposition for linear rational-expectations models.
- [mackowiak_wiederholt2009](@cite) — Multi-block shared-capacity rational inattention in pricing.
- [mankiw_reis2002](@cite) — Sticky information versus sticky prices.
- [miao_wu_young2022](@cite) — Multivariate LQG rational inattention with state-feedback separation.
- [rouwenhorst1995](@cite) — Finite-state Markov discretization for persistent AR(1) processes.
- [schmitt_grohe_uribe2004](@cite) — Second-order perturbation approximations of dynamic stochastic economies.
- [sims2002](@cite) — Solving linear rational-expectations systems in canonical form.
- [sims2003](@cite) — Implications of Shannon-capacity rational inattention.
- [tauchen1986](@cite) — Finite-state Markov-chain approximation of continuous autoregressions.

**See also:** [Perturbation & Local Solvers](@ref solvers_perturbation), [Global Projection, PFI & VFI Solvers](@ref solvers_global), [Heterogeneous-Agent Economies](@ref heterogeneous_agents), [OLG & Continuous-Time Models](@ref olg_continuous_time), [Structural Estimation](@ref structural_estimation), [Rational Inattention](@ref rational_inattention), [Policy Counterfactuals](@ref policy_counterfactuals), [Extending Blocks, Agents & Information Structures](@ref extending_blocks), [Migrating Structural Models to v2.0](@ref dsge_migration_v2).

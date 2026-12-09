# [Structural Macro v1 to v2 Migration Cookbook](@id dsge_migration_v2)

`MacroEconometricModels.jl` `v2.0.0` unifies representative-agent DSGE, heterogeneous-agent (HANK / Aiyagari / Huggett / Khan–Thomas / Bewley banks), overlapping-generations, continuous-time HJB-KFE, rational-inattention, and structural estimation workflows onto one domain-agnostic, pure-data intermediate representation (`Economy`, `EquationBlock`, `AgentBlock`, `ObservationModel`, `PriorSpec`, `EstimationProblem`). This cookbook maps every `v1` pattern to its idiomatic `v2.0.0` replacement with side-by-side tables and before/after code recipes.

## At-a-Glance Migration Summary

| Area | `v1` Pattern | `v2.0.0` Replacement |
|---|---|---|
| Structural equations | `@dsge` | `@model` / `@block` (`Economy`, `EquationBlock`) |
| Expectations | `E[x[t+1]]` (clashed with ASCII `E`) | `𝔼[x[t+1]]`, `𝔼[p[t] \| t - k]`, `𝔼[π[t+1] \| :info]`, nested `𝔼[V[t+1]^(1-γ)]^(1/(1-γ))` |
| Optimization & constraints | Hand-derived FOCs, VFI metadata, `parse_constraint` | `@optimize` auto-FOCs; `@constraints` (`⟂` complementarity, bounds, inequalities) |
| HA, OLG & Continuous time | `HouseholdSystem`, `CTAiyagari`, `LifeCycleOLG`, `ModelSpec`, `to_spec` | `@agent` + `Economy` + `Presets.*`; unified `steady_state` & `transition` |
| Rational Inattention & behavioral | `to_statespace`, `coibion_gorodnichenko_test`, `behavioral` | `@information` + `Shannon` / `MultiBlockRISolution`, `to_state_space`, `test_coibion_gorodnichenko`, `apply_behavioral` / `apply_information` |
| Estimation & priors | `dynare_prior`, `estimate_dsge_bayes(..., observables=...)` | `@observe` + `@priors` (`BetaMS`, `GammaMS`, `NormalMS`, `InvGamma1MS`, `InvGamma2MS`) + `EstimationProblem` + `estimate(prob, algo)` |

---

## 1. `@dsge` to `@model` / `@block`

`@model` builds an immutable `Economy` directly (no `Core.eval` closures), while `@block` builds reusable `EquationBlock` components with explicit `@inputs` and `@outputs` ports.

| Feature | `v1` (`@dsge`) | `v2.0.0` (`@model` / `@block`) |
|---|---|---|
| Equation labeling | Positional expressions only | Named rules `:label => lhs = rhs` |
| Derived parameters | Recomputed manually inside equations or callbacks | Declarative `r_ss := 1 / β - 1 + δ` (auto-propagated under AD) |
| Parameter bounds | Passed later during estimation | Inline `α = 0.36 ∈ (0, 1)` (or `in (0, 1)`) |
| Log-linearization | Manual `exp(Y[t])`, `exp(C[t])` substitution | `@var Y > 0 scale=:log` lowered by `LogScaleTransformPass` |
| Shock variances & correlations | Unit shocks scaled manually (`σ * ε[t]`) | `@shocks ε_a ~ Normal(0, σ_a)` and `corr(ε_1, ε_2) = ρ_12` |
| Steady state & targeting | `compute_steady_state(spec)` (unvalidated analytical hook) | `steady_state(econ)` (validates `@steady_state` residuals, supports `@calibrate`) |

**Before (`v1`)**:

```julia
spec = @dsge begin
    @parameters α = 0.36, β = 0.99, δ = 0.025, ρ = 0.95, σ_a = 0.01
    @variables Y, C, K, A
    @shocks ε_a
    @equations begin
        exp(Y[t]) = exp(A[t]) * exp(K[t-1])^α
        exp(C[t]) + exp(K[t]) = exp(Y[t]) + (1 - δ) * exp(K[t-1])
        exp(-C[t]) = β * E[exp(-C[t+1]) * (α * exp(A[t+1]) * exp(K[t])^(α - 1) + 1 - δ)]
        A[t] = ρ * A[t-1] + σ_a * ε_a[t]
    end
end
spec = compute_steady_state(spec)
sol  = solve(spec; method=:gensys)
```

**After (`v2.0.0`)**:

```julia
rbc = @model CanonicalRBC begin
    @parameters begin
        α = 0.36 ∈ (0, 1)
        β = 0.99 ∈ (0, 1)
        δ = 0.025
        ρ = 0.95
        σ_a = 0.01
        r_ss  := 1 / β - 1 + δ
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
ss  = steady_state(rbc)
sol = solve(rbc, Perturbation(; order=1); ss=ss)
```

---

## 2. Expectations (`𝔼[...]`) & Freeing ASCII `E`

Replacing ASCII `E[...]` with Unicode `𝔼[...]` (`\bbE<Tab>`) removes the symbol collision so `E` is an ordinary endogenous variable name (exchange rate, effort, or endowment) and enables typed expectation lifting (`ExpectationLiftPass`):

| Expectation Form | `v1` Workaround | `v2.0.0` Syntax |
|---|---|---|
| Standard rational expectation | `E[x[t+1]]` (reserved ASCII `E`) | `𝔼[x[t+1]]` (ASCII `E[t]` is now a normal variable) |
| Lagged information set | Manual auxiliary state chain | `𝔼[p[t] \| t - k]` |
| Channel-tagged survey / RI belief | Not expressible in equations | `𝔼[π[t+1] \| :info]` and `𝔼[π[t+1] \| :info, t - 1]` |
| Nested Epstein–Zin certainty equivalent | Hand-lifted auxiliary certainty-equivalent variable | `𝔼[V[t+1]^(1 - γ)]^(1 / (1 - γ))` (auto-lifted for order 2–3) |

**After (`v2.0.0`)**:

```julia
fx_and_ez = @model OpenEconExpectations begin
    @parameters β = 0.99, γ = 10.0, ψ = 0.5, ρ = 0.8, σ = 0.01
    @variables E, p, w, C, V
    @shocks ε ~ Normal(0, σ)
    @equations begin
        :uip   => E[t] = 𝔼[E[t+1]] - 0.1 * p[t]          # ASCII E is a regular variable
        :price => p[t] = ρ * p[t-1] + ε[t]
        :wage  => w[t] = 𝔼[p[t] | t - 2]                  # lagged information vintage
        :ez    => V[t] = ((1 - β) * C[t]^(1 - ψ) +
                          β * 𝔼[V[t+1]^(1 - γ)]^((1 - ψ) / (1 - γ)))^(1 / (1 - ψ))
    end
end
```

---

## 3. Auto-FOCs (`@optimize`) & Unified `@constraints`

`@optimize` differentiates intertemporal objectives symbolically (`sym_diff` + `OptimizeFOCPass`) to emit first-order conditions for perturbation, perfect foresight, and direct Bellman VFI—eliminating hand-derived Euler equations and separate VFI metadata. `@constraints` replaces string-based `parse_constraint` with typed complementarity (`⟂`, `\perp<Tab>`), box bounds, and nonlinear inequalities shared across `steady_state(; solver=:madnlp)`, `transition`, and `occbin_solve`.

| Capability | `v1` Pattern | `v2.0.0` Replacement |
|---|---|---|
| Euler / labor FOCs & VFI | Hand-written FOCs + separate `vfi_solver` utility hooks | `@optimize` (`@objective discount=... flow=...`, `@choose`, `@subject_to`) |
| Occasionally binding constraints | `parse_constraint("i >= i_min", ...)` | `@constraints` with `:zlb => (i_nom[t] >= i_min) ⟂ :taylor` |
| Constrained steady states & transitions | Separate bound tuples / manual `MadNLP` setup | Same `@constraints` block dispatched to `steady_state(; solver=:madnlp)`, `transition`, `occbin_solve` |

**Before (`v1`)**:

```julia
c_zlb = parse_constraint("i_nom >= -0.01", spec)
ob    = occbin_solve(spec, shock_path, c_zlb)
```

**After (`v2.0.0`)**:

```julia
opt_rbc = @model OptRBC begin
    @parameters α = 0.36, β = 0.99, δ = 0.025, σ = 2.0, χ = 1.5, φ = 1.0, ρ = 0.9, σ_a = 0.01
    @variables C, L, K, A
    @shocks ε ~ Normal(0, σ_a)
    @equations begin
        :tfp => log(A[t]) = ρ * log(A[t-1]) + ε[t]
    end
    @optimize begin
        @objective discount=β flow=(C[t]^(1 - σ) / (1 - σ) - χ * L[t]^(1 + φ) / (1 + φ))
        @choose C, L, K
        @subject_to begin
            :budget    => C[t] + K[t] = A[t] * K[t-1]^α * L[t]^(1 - α) + (1 - δ) * K[t-1]
            :borrowing => K[t] >= 0
        end
    end
end

# ZLB complementarity inside @model:
# @constraints begin
#     :zlb => (i_nom[t] >= i_min) ⟂ :taylor
# end
# ob = occbin_solve(nk_zlb, shock_path)
```

---

## 4. Heterogeneous Agents, OLG & Continuous Time

In `v2.0.0`, discrete-time HA, two-asset HANK, continuous-time HJB-KFE, life-cycle OLG, lumpy firms, intermediaries, and DCEGM retirement blocks all compile through one [`@agent`](@ref) macro and compose with aggregate `@block` components inside [`Economy`](@ref). Canonical benchmark models live in [`Presets`](@ref), eliminating `ModelSpec`, `to_spec`, and family-specific steady-state/transition verb names.

| `v1` Constructor / Verb | `v2.0.0` Replacement |
|---|---|
| `HouseholdSystem` + `ModelSpec` / `to_spec` | `@agent ... (@time discrete infinite)` + `Economy(...)` or `Presets.krusell_smith`, `Presets.huggett`, `Presets.one_asset_hank`, `Presets.two_asset_hank` |
| `CTAiyagari`, `CTTwoAsset` | `@agent ... (@time continuous infinite)` + `@drift` or `Presets.continuous_aiyagari`, `Presets.kmv_two_asset` |
| `LifeCycleOLG`, `BlanchardOLG` | `@agent ... (@time discrete ages=1:J)` + `@demographics` or `Presets.lifecycle_olg`, `Presets.blanchard_olg` |
| `khan_thomas_example`, `IntermediarySystem`, `dcegm_retirement_model` | `Presets.khan_thomas`, `Presets.bewley_banks`, `Presets.dcegm_retirement` |
| `compute_steady_state` / `ct_steady_state` / `lifecycle_steady_state` | `steady_state(econ)` |
| `perfect_foresight` / `ct_mit_shock` / `lifecycle_transition` | `transition(econ, shock_path; ss=ss)` |
| `solve(spec; method=:ssj, T_horizon=40, n_reduced=10)` | `solve(econ, SSJ(; T_horizon=40, n_reduced=10); ss=ss)` |

**Before (`v1`)**:

```julia
m_ct  = CTAiyagari(; I=80)
ss_ct = ct_steady_state(m_ct; tol=1e-4)
tr_ct = ct_mit_shock(m_ct, ss_ct, z_path; dt=0.25)

spec_ks = to_spec(load_ha_example(:krusell_smith))
ss_ks   = compute_steady_state(spec_ks)
sol_ks  = solve(spec_ks; method=:ssj, ss=ss_ks, T_horizon=40, n_reduced=10)
```

**After (`v2.0.0`)**:

```julia
ct_econ = Presets.continuous_aiyagari(; I=80)
ss_ct   = steady_state(ct_econ; tol=1e-4)
tr_ct   = transition(ct_econ, z_path; ss=ss_ct)

ks_econ = Presets.krusell_smith(; n_a=40, n_e=3, a_max=200.0)
ss_ks   = steady_state(ks_econ; tol=1e-3)
sol_ks  = solve(ks_econ, SSJ(; T_horizon=40, n_reduced=10); ss=ss_ks)
```

---

## 5. Rational Inattention & Information Frictions

Information frictions are now first-class [`AbstractInformationStructure`](@ref) values (`FullInformation`, `Shannon`, `StickyInformation`, `CognitiveDiscounting`, `NoisyChannel`) declared inside `@information` blocks or attached pre-GE via [`with_information`](@ref). Multi-block attention allocation generalizes to arbitrary ``K \ge 2`` multi-shock blocks in [`MultiBlockRISolution`](@ref), and verb-first naming removes legacy inconsistencies:

| `v1` Symbol | `v2.0.0` Symbol | Role |
|---|---|---|
| Manual `MWAttentionResult` (2-block scalar only) | `@information` + `Shannon(capacity=κ)` / `MultiBlockRISolution` (`K >= 2`, multi-shock) | Multi-block rational inattention |
| `to_statespace(sol)` | `to_state_space(sol; observables=:all)` | Convert RI / DSGE solution to `StateSpaceModel` |
| `coibion_gorodnichenko_test(y, f)` | `test_coibion_gorodnichenko(realized, forecast)` | Coibion–Gorodnichenko (2015) predictability test |
| `behavioral(ce; ...)` | `apply_behavioral(ce, info)` / `apply_information(J, info)` | Apply information frictions to causal effects or SSJ Jacobians |

**Before (`v1`)**:

```julia
ssm = to_statespace(ri_sol; observables=:actions)
cg  = coibion_gorodnichenko_test(realized, forecast)
ce_b = behavioral(ce; m=0.75)
```

**After (`v2.0.0`)**:

```julia
mw = @model MWMultiBlock begin
    @parameters ρ_a = 0.9, σ_a = 0.01, ρ_i = 0.5, σ_i = 0.05, β = 0.99, κ = 1.0
    @variables x_a, x_i
    @shocks begin
        ε_a ~ Normal(0, σ_a)
        ε_i ~ Normal(0, σ_i)
    end
    @equations begin
        :agg_law  => x_a[t] = ρ_a * x_a[t-1] + ε_a[t]
        :idio_law => x_i[t] = ρ_i * x_i[t-1] + ε_i[t]
    end
    @information :firms begin
        channel = Shannon(capacity=κ, units=:bits)
        noise = :idiosyncratic
        discount = β
        :agg  => track(x_a[t], weight=1.0)
        :idio => track(x_i[t], weight=1.0)
    end
end
mw_sol = solve(mw; strategic_complementarity=0.85, horizon=20)
ssm    = to_state_space(mw_sol; observables=:actions)
cg     = test_coibion_gorodnichenko(realized, forecast)
ce_b   = apply_behavioral(ce, CognitiveDiscounting(0.75))
J_ri   = apply_information(J_re, Shannon(capacity=0.5))
```

---

## 6. Empirical Layer & Moment-Matched Priors

In `v2.0.0`, empirical measurement equations and prior beliefs are orthogonal containers ([`@observe`](@ref), [`@priors`](@ref)) bound inside [`EstimationProblem`](@ref) and estimated with typed algorithm structs via [`estimate`](@ref). Moment-matched prior constructors replace the legacy `dynare_prior` helper with explicit distribution-family names:

| `v1` Pattern | `v2.0.0` Replacement |
|---|---|
| `dynare_prior(:beta, 0.7, 0.1)` | `BetaMS(0.7, 0.1)` (or `BetaMS(m, s; lower=a, upper=b)`) |
| `dynare_prior(:gamma, 2.0, 0.5)` | `GammaMS(2.0, 0.5)` |
| `dynare_prior(:normal, 1.5, 0.25)` | `NormalMS(1.5, 0.25)` (with optional `in (lo, hi)` exact truncation) |
| `dynare_prior(:inv_gamma, 0.01, 0.05)` | `InvGamma1MS(0.01, 0.05)` (on standard deviation ``\sigma``) |
| `dynare_prior(:inv_gamma2, 0.04, 0.02)` | `InvGamma2MS(0.04, 0.02)` (on variance ``\sigma^2``) |
| `estimate_dsge_bayes(spec, Y, θ0; priors=d, observables=[:y], measurement_error=[0.02], method=:smc)` | `prob = EstimationProblem(econ, obs, Y; priors=pr); estimate(prob, SMC())` |
| `estimate_dsge(spec, Y, pnames; method=:irf_matching)` | `estimate(prob, IRFMatching())` / `SMM()` / `AnalyticalGMM()` |
| `estimate_dsge_var(spec, Y, p; priors=d, lambda=1.0)` | `estimate(prob, DSGEVAR(; p=p, lambda=1.0))` |

**Before (`v1`)**:

```julia
priors = Dict(
    :rho     => dynare_prior(:beta, 0.7, 0.1),
    :phi_pi  => dynare_prior(:normal, 1.5, 0.25),
    :sigma_a => dynare_prior(:inv_gamma, 0.01, 0.05),
)
fit = estimate_dsge_bayes(spec, Y, Dict(:rho => 0.7, :phi_pi => 1.5, :sigma_a => 0.01);
                          priors=priors, method=:smc, observables=[:y, :pi],
                          measurement_error=[0.02, 0.02], n_draws=500)
```

**After (`v2.0.0`)**:

```julia
obs = @observe MacroObs begin
    @parameters begin
        sigma_me = 0.02
    end
    y_obs[t]  ~ y[t] + Normal(0, sigma_me)
    pi_obs[t] ~ pi[t] + Normal(0, sigma_me)
end
priors = @priors begin
    rho     ~ BetaMS(0.7, 0.1)
    phi_pi  ~ NormalMS(1.5, 0.25) in (1.01, 5.0)
    sigma_a ~ InvGamma1MS(0.01, 0.05)
end
prob = EstimationProblem(econ, obs, Y; priors=priors)
fit  = estimate(prob, SMC(; n_smc=500))
```

---

## 7. Complete End-to-End `v2.0.0` Workflow

The runnable example below executes the full `v2.0.0` pipeline—from declarative `@model` and `solve` through orthogonal `@observe`, `@priors`, `EstimationProblem`, `estimate_mode`, and `report`:

```@setup mig
using MacroEconometricModels, Distributions, Random
rng = Xoshiro(2026)
```

```@example mig
nk = @model MigNK begin
    @parameters begin
        β = 0.99 ∈ (0, 1)
        κ = 0.15
        φ_π = 1.5
        ρ_a = 0.75 ∈ (0, 1)
        σ_a = 0.01
    end
    @variables y, π_inf, i_nom, a
    @shocks ε_a ~ Normal(0, σ_a)
    @equations begin
        :is     => y[t] = 𝔼[y[t + 1]] - (i_nom[t] - 𝔼[π_inf[t + 1]]) + a[t]
        :nkpc   => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :taylor => i_nom[t] = φ_π * π_inf[t]
        :tfp    => a[t] = ρ_a * a[t - 1] + ε_a[t]
    end
end

sol = solve(nk, Perturbation(; order=1))
report(sol)
```

```@example mig
sim = simulate(sol, 60; rng=rng)
tsd = TimeSeriesData(hcat(sim[:, 1] .+ 0.005 .* randn(rng, 60),
                          sim[:, 2] .+ 0.005 .* randn(rng, 60));
                     varnames=["y_obs", "pi_obs"])

obs = @observe MigObs begin
    @parameters begin
        sigma_me = 0.005
    end
    y_obs[t]  ~ y[t] + Normal(0, sigma_me)
    pi_obs[t] ~ π_inf[t] + Normal(0, sigma_me)
end

pr = @priors begin
    ρ_a ~ BetaMS(0.70, 0.10)
    σ_a ~ InvGamma1MS(0.01, 0.01)
end

prob = EstimationProblem(nk, obs, tsd; priors=pr)
pl   = PartitionedLikelihood(prob)
(params = prob.param_names, init_loglik = round(pl(prob.theta0); digits=2))
```

```@example mig
pm = estimate_mode(prob)
pm
```

## References

- [achdou_etal2022](@cite)
- [auclert_etal2021](@cite)
- [coibion_gorodnichenko2015](@cite)
- [gabaix2020](@cite)
- [guerrieri_iacoviello2015](@cite)
- [herbst_schorfheide2015](@cite)
- [mackowiak_wiederholt2009](@cite)
- [sims2003](@cite)

**See also**: [DSL Overview](@ref dsl_overview), [Perturbation Solvers](@ref solvers_perturbation), [Global Solvers & Constraints](@ref solvers_global), [Heterogeneous Agents](@ref heterogeneous_agents), [OLG & Continuous Time](@ref olg_continuous_time), [Structural Estimation & Filtering](@ref structural_estimation), [Rational Inattention](@ref rational_inattention), [Policy Counterfactuals](@ref policy_counterfactuals), [Extending Blocks](@ref extending_blocks).

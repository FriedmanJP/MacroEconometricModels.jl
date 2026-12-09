# [Extending Blocks, Agents & Information Structures](@id extending_blocks)

**MacroEconometricModels.jl** is built on an open-world extension architecture: external packages and applied researchers can plug custom agent populations, aggregate blocks, information frictions, stochastic processes, discretization grids, and compiler passes directly into `Economy`, `steady_state`, `transition`, `economy_ssj_jacobian`, `solve`, and `compile` with zero edits to core package source.

## Open Extension Points

Every extension surface is an exported abstract supertype paired with a small, well-typed multiple-dispatch contract:

| Abstract Supertype | Required Methods | Integration Surface |
|---|---|---|
| `AbstractBlock` / `AbstractAgentBlock` | `block_name`, `block_ports`, `block_parameters`, `block_capabilities`, `block_steady_state`, `block_transition` | `Economy`, `steady_state`, `transition`, `economy_ssj_jacobian`, `solve(..., SSJ())` |
| `AbstractInformationStructure` | `information_noise`, `apply_information` | `with_information`, `apply_information`, `apply_behavioral`, pre-GE SSJ closure |
| `AbstractInformationCost` | Custom subtype passed as `cost_fn` to `Shannon` | `Shannon(; capacity=..., cost_fn=MyCost())` |
| `AbstractStochasticProcess` | `discretize_process` -> `IncomeProcess` or `CTPoissonIncome` | `@agent` `@shocks` (`e ~ MyProcess(...)`) |
| `AbstractGrid` | `build_grid(g, lb, ub)` -> sorted `Vector{Float64}` | Custom `AbstractAgentBlock` solvers and `HAGrid` builders |
| `AbstractIRPass` | `MacroEconometricModels.run_pass(pass, st)` -> `st` | `compile(ir; passes=...)` / `compile(econ; passes=...)` |

```@setup ext
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(2026)
```

## Custom Agent Blocks (`AbstractAgentBlock`)

Any custom subtype of `AbstractAgentBlock` (itself a subtype of `AbstractBlock`) joins general-equilibrium DAG assembly by implementing six methods:

1. `block_name(blk) -> Symbol` — unique block identifier inside `Economy`.
2. `block_ports(blk) -> (inputs::Vector{Symbol}, outputs::Vector{Symbol})` — declared aggregate input and output ports used by `validate_block_dag`.
3. `block_parameters(blk) -> Dict{Symbol,Float64}` — default parameter values owned by the block.
4. `block_capabilities(blk) -> Tuple` — tuple of `AbstractBlockCapability` traits advertising which solvers may run on the block.
5. `block_steady_state(blk, inputs::AbstractDict, params::AbstractDict) -> Dict{Symbol,Float64}` — stationary outputs given steady-state inputs and parameters.
6. `block_transition(blk, input_paths::AbstractDict, ss, params::AbstractDict, T::Int) -> Dict{Symbol,Vector{Float64}}` — length-`T` output paths given length-`T` input paths.

Because `block_jacobian(blk, T_horizon; inputs, params, ss, eps)` provides a generic central-difference MIT-shock fallback over `block_transition`, a custom block advertising `(HasMITTransition(), HasMitSSJ())` participates immediately in first-order sequence-space general-equilibrium closure [auclert_etal2021](@cite):

```math
H_U \, \mathrm{d}U + H_Z \, \mathrm{d}Z = 0, \qquad G_U = -H_U^{-1} H_Z
```

where:
- ``\mathrm{d}U \in \mathbb{R}^{n_U T}`` stacks the length-``T`` paths of general-equilibrium unknowns (e.g., aggregate capital ``K``),
- ``\mathrm{d}Z \in \mathbb{R}^{n_Z T}`` stacks exogenous aggregate shock paths (e.g., total factor productivity ``Z``),
- ``H_U`` and ``H_Z`` are the accumulated total sequence-space Jacobians of market-clearing targets with respect to unknowns and shocks along the validated block DAG,
- ``G_U`` is the linear general-equilibrium impulse-response operator returned by `economy_ssj_jacobian` and embedded inside `solve(econ, SSJ(...))`.

For blocks that compute analytical or fake-news Jacobians faster than central differences, override `MacroEconometricModels.block_jacobian` directly and include `HasFakeNewsSSJ()` in `block_capabilities`. Conversely, if a block contains non-differentiable discrete-choice kinks [iskhakov_etal2017](@cite), advertise only `(HasMITTransition(),)`: `steady_state` and `transition` continue to work while `solve(econ, SSJ())` raises a clear `SpecificationError`.

### End-to-End Custom Agent Plug-In

The example below implements a custom search-and-saving household block (`SearchHousehold <: AbstractAgentBlock`) with forward-looking interest-rate anticipation, composes it with `@block` firm and asset-market-clearing blocks inside `Economy`, and computes its stationary equilibrium and sequence-space general-equilibrium Jacobian:

```@example ext
struct SearchHousehold <: AbstractAgentBlock
    name::Symbol
    phi::Float64
    eta::Float64
end

MacroEconometricModels.block_name(b::SearchHousehold) = b.name
MacroEconometricModels.block_ports(::SearchHousehold) = (inputs=[:r, :w], outputs=[:A, :U])
MacroEconometricModels.block_parameters(b::SearchHousehold) = Dict(:phi => b.phi, :eta => b.eta)
MacroEconometricModels.block_capabilities(::SearchHousehold) = (HasMITTransition(), HasMitSSJ())

function MacroEconometricModels.block_steady_state(b::SearchHousehold,
                                                   inputs::AbstractDict,
                                                   params::AbstractDict)
    r = Float64(inputs[:r])
    w = Float64(inputs[:w])
    phi = get(params, :phi, b.phi)
    eta = get(params, :eta, b.eta)
    A_val = 2.0 + 18.0 * max(r + 0.02, 1e-4) + 1.5 * w
    U_val = clamp(0.15 / (1.0 + phi * max(w, 0.1)^eta), 0.01, 0.5)
    return Dict(:A => A_val, :U => U_val)
end

function MacroEconometricModels.block_transition(b::SearchHousehold,
                                                 input_paths::AbstractDict,
                                                 ss,
                                                 params::AbstractDict,
                                                 T::Int)
    r_p = Float64.(input_paths[:r])
    w_p = Float64.(input_paths[:w])
    phi = get(params, :phi, b.phi)
    eta = get(params, :eta, b.eta)
    A_p = Vector{Float64}(undef, T)
    U_p = Vector{Float64}(undef, T)
    for t in 1:T
        r_lead = t < T ? r_p[t + 1] : r_p[T]
        r_eff = 0.65 * r_p[t] + 0.35 * r_lead
        A_p[t] = 2.0 + 18.0 * max(r_eff + 0.02, 1e-4) + 1.5 * w_p[t]
        U_p[t] = clamp(0.15 / (1.0 + phi * max(w_p[t], 0.1)^eta), 0.01, 0.5)
    end
    return Dict(:A => A_p, :U => U_p)
end

firms_blk = @block Firms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.05
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t-1]^(alpha - 1) - delta
        :w => w[t] = (1 - alpha) * Z[t] * K[t-1]^alpha
        :Y => Y[t] = Z[t] * K[t-1]^alpha
    end
end

mkt_blk = @block AssetMkt begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end

hh_blk = SearchHousehold(:search_hh, 2.0, 1.0)
econ = Economy(firms_blk, hh_blk, mkt_blk;
    name=:custom_search_econ,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns => [:K],
        :ge_targets => [:asset_mkt],
        :ge_shocks => [:Z],
        :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds => (0.5, 20.0),
        :shock_rho => 0.9,
        :shock_sigma => 0.01,
    ])

ss = steady_state(econ; tol=1e-8)
ge = economy_ssj_jacobian(econ, 10;
    unknowns=[:K], targets=[:asset_mkt], shocks=[:Z],
    exogenous=Dict(:K => ss[:K], :Z => 1.0))

(K_ss = round(ss[:K]; digits=3),
 U_ss = round(ss[:U]; digits=4),
 asset_res = round(abs(ss[:asset_mkt]); sigdigits=2),
 G_U_impact = round(ge.G_U[1, 1]; digits=4))
```

Solve the linear sequence-space general-equilibrium dynamics with `SSJ` and inspect the formatted impulse response table:

```@example ext
sol = solve(econ, SSJ(; T_horizon=14, n_reduced=5); ss=ss)
report(irf(sol, 6))
```

Evaluate a deterministic nonlinear MIT transition path against the exact same custom `Economy`:

```@example ext
z_mit = [1.0 + 0.01 * 0.9^(t - 1) for t in 1:8]
tr = transition(econ, z_mit; ss=ss, tol=1e-6)
(converged = tr.converged,
 max_residual = round(tr.max_residual; sigdigits=2),
 K_t1 = round(tr.paths[:K][1]; digits=4),
 U_t1 = round(tr.paths[:U][1]; digits=4))
```

## Custom Information Structures & Costs

Information frictions decouple cleanly from block solvers through two open abstract supertypes:

- **`AbstractInformationStructure`** requires `information_noise(s) -> Symbol` (`:common` or `:idiosyncratic`) and `apply_information(J::AbstractMatrix{T}, s) -> Matrix{T}` mapping a full-information ``T \times T`` sequence-space Jacobian ``J`` into its friction-attenuated counterpart [sims2003, mankiw_reis2002, gabaix2020, auclert_rognlie_straub2020](@cite).
- **`AbstractInformationCost`** lets extensions parameterize non-Shannon cost functionals passed via `Shannon(; capacity=..., cost_fn=MyCost())` (default: `ShannonEntropy()`).

Calling `with_information(econ, :block_name => info)` wraps `AbstractBlock` in `InformationDecoratedBlock` and `AbstractAgentBlock` in `AgentInformationBlock` (preserving `isa AbstractAgentBlock`), appends `HasInformationFriction()` (and `HasRationalInattention()` for `Shannon`) to `block_capabilities`, keeps `block_steady_state` bit-identical by first-order certainty equivalence, and applies `apply_information` inside `block_jacobian` **before** general-equilibrium closure:

```@example ext
struct TsallisCost <: AbstractInformationCost
    q::Float64
end

struct TwoSpeedAttention <: AbstractInformationStructure
    lambda_fast::Float64
    lambda_slow::Float64
    weight::Float64
    noise::Symbol
end

MacroEconometricModels.information_noise(s::TwoSpeedAttention) = s.noise
function MacroEconometricModels.apply_information(J::AbstractMatrix{T},
                                                  s::TwoSpeedAttention) where {T<:AbstractFloat}
    J_fast = apply_information(J, StickyInformation(s.lambda_fast))
    J_slow = apply_information(J, StickyInformation(s.lambda_slow))
    return s.weight .* J_fast .+ (one(T) - s.weight) .* J_slow
end

att = TwoSpeedAttention(0.75, 0.15, 0.5, :idiosyncratic)
econ_att = with_information(econ, :search_hh => att)
ss_att = steady_state(econ_att; tol=1e-8)
sol_att = solve(econ_att, SSJ(; T_horizon=14, n_reduced=5); ss=ss_att)
sh_tsallis = Shannon(capacity=1.0, cost_fn=TsallisCost(1.5))

(has_info_cap = has_capability(econ_att.blocks[2], HasInformationFriction),
 preserves_agent = econ_att.blocks[2] isa AbstractAgentBlock,
 ss_diff = abs(ss_att[:K] - ss[:K]),
 K_irf_fire_t1 = round(sol.irf_paths[:Z][:K][1]; digits=5),
 K_irf_att_t1 = round(sol_att.irf_paths[:Z][:K][1]; digits=5),
 custom_cost_fn = nameof(typeof(sh_tsallis.cost_fn)))
```

## Custom Stochastic Processes & State Grids

### Stochastic Processes (`AbstractStochasticProcess`)

Built-in `@agent` shock processes (`Rouwenhorst`, `Tauchen`, `DiscreteMarkov`, `UniformProcess`, `PoissonJump`) [rouwenhorst1995, tauchen1986, achdou_etal2022](@cite) all lower through one open generic function: `discretize_process(p::AbstractStochasticProcess)`. Returning an `IncomeProcess{Float64}(transition, states, stationary_dist, :tag)` enables discrete-time `@agent` blocks; returning `CTPoissonIncome{Float64}(states, rates)` enables continuous-time HJB–KFE `@agent` blocks. Once `discretize_process` is defined, `e ~ MyProcess(...)` works natively inside `@agent @shocks`.

### Discretization Grids (`AbstractGrid`)

Built-in grids (`DoubleExpGrid`, `GeometricGrid`, `UniformGrid`, `PowerGrid`) lower through `build_grid(g::AbstractGrid, lb::Real, ub::Real) -> Vector{Float64}`. External packages can define custom node distributions (e.g., Chebyshev–Lobatto, piecewise-refined, or adaptive quantile grids) by subtyping `AbstractGrid` and implementing `build_grid` for direct use inside custom `AbstractAgentBlock` solvers and `HAGrid` workflows:

```@example ext
struct TwoStateRegimeProcess <: AbstractStochasticProcess
    low::Float64
    high::Float64
    p_stay::Float64
end

function MacroEconometricModels.discretize_process(p::TwoStateRegimeProcess)
    q = 1.0 - p.p_stay
    P = [p.p_stay q; q p.p_stay]
    return IncomeProcess{Float64}(P, [p.low, p.high], [0.5, 0.5], :regime)
end

struct ChebyshevNodeGrid <: AbstractGrid
    n::Int
end

function MacroEconometricModels.build_grid(g::ChebyshevNodeGrid, lb::Real, ub::Real)
    lo, hi = Float64(lb), Float64(ub)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return Float64[mid - half * cos(pi * (i - 1) / (g.n - 1)) for i in 1:g.n]
end

regime_hh = @agent RegimeHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.95
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 12.0] grid=DoubleExpGrid(20)
    end
    @shocks begin
        e ~ TwoStateRegimeProcess(0.7, 1.3, 0.9)
    end
    @controls c
    @objective discount=beta flow=(c^(1 - sigma) / (1 - sigma))
    @transition begin
        a' = (1 + r) * a + w * e - c
    end
    @constraints begin
        a >= 0.0
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

ip = discretize_process(regime_hh.ir.processes[1].second)
cheb_nodes = build_grid(ChebyshevNodeGrid(7), 0.0, 10.0)

(ports = block_ports(regime_hh),
 has_fake_news = has_capability(regime_hh, HasFakeNewsSSJ),
 proc_states = ip.states,
 proc_mean = dot(ip.stationary_dist, ip.states),
 cheb_bounds = (cheb_nodes[1], cheb_nodes[end]),
 cheb_sorted = issorted(cheb_nodes))
```

## Custom Compiler Passes (`AbstractIRPass`)

`compile(econ; passes=...)` executes an ordered vector of `AbstractIRPass` instances over the mutable compiler state (`st.parameters`, `st.variables`, `st.shocks`, `st.equations`, `st.constraints`, `st.information`, `st.steady_state_exprs`, `st.calibrations`) before lowering to `TapeKernel`. External packages can implement static lint checks, domain-specific normalizations, or equation-tagging passes by subtyping `AbstractIRPass`, defining `MacroEconometricModels.run_pass(pass::MyPass, st)` returning `st`, and splicing the pass into `default_passes(econ.ir)`. If a custom pass vector omits `DependencyAndSparsityPass()`, `compile` automatically runs it before bytecode generation so sparsity and parameter partitions remain valid:

```@example ext
struct EquationLabelAuditPass <: AbstractIRPass
    required::Vector{Symbol}
    seen::Vector{Symbol}
end

function MacroEconometricModels.run_pass(pass::EquationLabelAuditPass, st)
    empty!(pass.seen)
    for eq in st.equations
        push!(pass.seen, eq.label)
    end
    for req in pass.required
        req in pass.seen || throw(SpecificationError(
            "EquationLabelAuditPass: missing required equation `:$req`.";
            context="EquationLabelAuditPass"))
    end
    return st
end

mini_nk = @model MiniNK begin
    @parameters begin
        β = 0.99
        κ = 0.15
        φ_π = 1.5
        ρ_a = 0.8
    end
    @variables y, π_inf, i_nom, a
    @shocks ε_a ~ Normal(0, 0.01)
    @equations begin
        :is => y[t] = 𝔼[y[t+1]] - (i_nom[t] - 𝔼[π_inf[t+1]]) + a[t]
        :pc => π_inf[t] = β * 𝔼[π_inf[t+1]] + κ * y[t]
        :tr => i_nom[t] = φ_π * π_inf[t]
        :ar => a[t] = ρ_a * a[t-1] + ε_a[t]
    end
end

audit = EquationLabelAuditPass([:is, :pc, :tr], Symbol[])
base_passes = default_passes(mini_nk.ir)
custom_passes = AbstractIRPass[base_passes[1], audit, base_passes[2:end]...]
ce_custom = compile(mini_nk; passes=custom_passes)

(audited_labels = copy(audit.seen),
 n_endog = length(ce_custom.endog),
 n_tape_ops = length(ce_custom.kernel.ops))
```

## References

- [achdou_etal2022](@cite) — Continuous-time HJB–KFE heterogeneous-agent models and Poisson jump income processes.
- [auclert_etal2021](@cite) — Sequence-space Jacobian DAG composition and general-equilibrium linear dynamics.
- [auclert_rognlie_straub2020](@cite) — Information frictions applied to sequence-space Jacobians before general-equilibrium closure.
- [gabaix2020](@cite) — Cognitive discounting behavioral expectations operator.
- [iskhakov_etal2017](@cite) — Discrete-continuous choice kinks and non-differentiable agent value functions.
- [mankiw_reis2002](@cite) — Sticky information updating dynamics.
- [rouwenhorst1995](@cite) — Finite-state Markov discretization for persistent AR(1) idiosyncratic shocks.
- [sims2003](@cite) — Shannon mutual-information rational inattention channels.
- [tauchen1986](@cite) — Finite-state Markov approximation of continuous autoregressions.

**See also:** [Macro DSL & Economy Architecture](@ref dsl_overview), [Heterogeneous-Agent Economies](@ref heterogeneous_agents), [OLG & Continuous-Time Models](@ref olg_continuous_time), [Rational Inattention](@ref rational_inattention), [Perturbation & Local Solvers](@ref solvers_perturbation), [Global Projection, PFI & VFI Solvers](@ref solvers_global), [Structural Estimation](@ref structural_estimation), [Policy Counterfactuals](@ref policy_counterfactuals), [Migrating Structural Models to v2.0](@ref dsge_migration_v2).

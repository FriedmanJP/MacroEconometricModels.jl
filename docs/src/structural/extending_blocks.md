# [Custom Model Extensions](@id extending_blocks)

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
| `AbstractIRPass` | `MacroEconometricModels.run_pass(pass, st)` -> `st` | `compile(ir; passes=...)` and `compile(econ; passes=...)` |

```@setup ext
using MacroEconometricModels, LinearAlgebra, Random
rng = Xoshiro(2026)
```

## Custom Agent Blocks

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
- ``\mathrm{d}U \in \mathbb{R}^{n_U T}`` stacks the length-``T`` paths of general-equilibrium unknowns (for example, aggregate capital ``K``),
- ``\mathrm{d}Z \in \mathbb{R}^{n_Z T}`` stacks exogenous aggregate shock paths (for example, total factor productivity ``Z``),
- ``H_U`` and ``H_Z`` are the accumulated total sequence-space Jacobians of market-clearing targets with respect to unknowns and shocks along the validated block DAG,
- ``G_U`` is the linear general-equilibrium impulse-response operator returned by `economy_ssj_jacobian` and embedded inside `solve(econ, SSJ(...))`.

For blocks that compute analytical or fake-news Jacobians faster than central differences, override `MacroEconometricModels.block_jacobian` directly and include `HasFakeNewsSSJ()` in `block_capabilities`. Conversely, if a block contains non-differentiable discrete-choice kinks [iskhakov_etal2017](@cite), advertise only `(HasMITTransition(),)`: `steady_state` and `transition` continue to work while `solve(econ, SSJ())` raises a `SpecificationError`. For a full built-in open-world `AbstractBlock` plug-in advertising `(HasMITTransition(), HasGlobalVFI())`, see `EndogenousPricingBlock` in [Sovereign Default Pricing](@ref sovereign_default).

### General-Equilibrium Plug-In

The example below implements a calibrated target-wealth household block (`BufferStockHousehold <: AbstractAgentBlock`) anchored to quarterly macroeconomic capital-output ratios (``\beta = 0.99, \alpha = 0.36, \delta = 0.025``, steady-state real rate ``r^* = 1/\beta - 1 \approx 0.0101``, target wealth-to-wage ratio ``\bar{a} = K^* / w^* \approx 16.03``) with forward-looking interest-rate anticipation, composes it with `@block` firm and asset-market-clearing blocks inside `Economy`, and computes its stationary equilibrium:

```@example ext
struct BufferStockHousehold <: AbstractAgentBlock
    name::Symbol
    a_bar::Float64
    chi_r::Float64
    r_ref::Float64
    u_scale::Float64
end

MacroEconometricModels.block_name(b::BufferStockHousehold) = b.name
MacroEconometricModels.block_ports(::BufferStockHousehold) = (inputs=[:r, :w], outputs=[:A, :U])
MacroEconometricModels.block_parameters(b::BufferStockHousehold) =
    Dict(:a_bar => b.a_bar, :chi_r => b.chi_r, :r_ref => b.r_ref, :u_scale => b.u_scale)
MacroEconometricModels.block_capabilities(::BufferStockHousehold) = (HasMITTransition(), HasMitSSJ())

function MacroEconometricModels.block_steady_state(b::BufferStockHousehold,
                                                   inputs::AbstractDict, params::AbstractDict)
    r, w = Float64(inputs[:r]), Float64(inputs[:w])
    a_bar, chi_r = get(params, :a_bar, b.a_bar), get(params, :chi_r, b.chi_r)
    r_ref, u_scale = get(params, :r_ref, b.r_ref), get(params, :u_scale, b.u_scale)
    return Dict(:A => a_bar * w + chi_r * (r - r_ref),
                :U => clamp(0.055 * (u_scale / max(w, 0.25)), 0.02, 0.20))
end

function MacroEconometricModels.block_transition(b::BufferStockHousehold,
                                                 input_paths::AbstractDict, ss, params::AbstractDict, T::Int)
    r_p, w_p = Float64.(input_paths[:r]), Float64.(input_paths[:w])
    a_bar, chi_r = get(params, :a_bar, b.a_bar), get(params, :chi_r, b.chi_r)
    r_ref, u_scale = get(params, :r_ref, b.r_ref), get(params, :u_scale, b.u_scale)
    A_p, U_p = Vector{Float64}(undef, T), Vector{Float64}(undef, T)
    for t in 1:T
        r_eff = 0.65 * r_p[t] + 0.35 * (t < T ? r_p[t + 1] : r_p[T])
        A_p[t] = a_bar * w_p[t] + chi_r * (r_eff - r_ref)
        U_p[t] = clamp(0.055 * (u_scale / max(w_p[t], 0.25)), 0.02, 0.20)
    end
    return Dict(:A => A_p, :U => U_p)
end

firms_blk = @block Firms begin
    @inputs K, Z
    @outputs r, w, Y
    @parameters begin
        alpha = 0.36
        delta = 0.025
    end
    @equations begin
        :r => r[t] = alpha * Z[t] * K[t - 1]^(alpha - 1.0) - delta
        :w => w[t] = (1.0 - alpha) * Z[t] * K[t - 1]^alpha
        :Y => Y[t] = Z[t] * K[t - 1]^alpha
    end
end

mkt_blk = @block AssetMkt begin
    @inputs A, K
    @outputs asset_mkt
    @equations begin
        :asset_mkt => asset_mkt[t] = A[t] - K[t]
    end
end

r_ref = 1.0 / 0.99 - 1.0
K_ref = (0.36 / (r_ref + 0.025))^(1.0 / (1.0 - 0.36))
w_ref = 0.64 * K_ref^0.36
hh_blk = BufferStockHousehold(:buffer_hh, K_ref / w_ref, 200.0, r_ref, w_ref)
econ = Economy(firms_blk, hh_blk, mkt_blk;
    name=:custom_buffer_econ,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:K],
        :ge_targets   => [:asset_mkt],
        :ge_shocks    => [:Z],
        :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds    => (15.0, 70.0),
        :shock_rho    => 0.95,
        :shock_sigma  => 0.007,
    ])

ss = steady_state(econ; tol=1e-10)
report(ss)
```

Solve the linear sequence-space general-equilibrium dynamics with `SSJ` and inspect the formatted impulse response table:

```@example ext
sol = solve(econ, SSJ(; T_horizon=30, n_reduced=8); ss=ss)
report(irf(sol, 10))
```

Evaluate a deterministic nonlinear MIT transition path against the exact same custom `Economy`:

```@example ext
z_mit = [1.0 + 0.01 * 0.95^(t - 1) for t in 1:20]
tr = transition(econ, z_mit; ss=ss, tol=1e-8)
report(tr)
```

## Custom Information Structures

Information frictions decouple cleanly from block solvers through `AbstractInformationStructure`, which requires `information_noise(s) -> Symbol` (`:common` or `:idiosyncratic`) and `apply_information(J::AbstractMatrix{T}, s) -> Matrix{T}` mapping a full-information ``T \times T`` sequence-space Jacobian ``J`` into its friction-attenuated counterpart [sims2003, mankiw_reis2002, gabaix2020, auclert_rognlie_straub2020](@cite).

Calling `with_information(econ, :block_name => info)` wraps `AbstractBlock` in `InformationDecoratedBlock` and `AbstractAgentBlock` in `AgentInformationBlock` (preserving `isa AbstractAgentBlock`), appends `HasInformationFriction()` (and `HasRationalInattention()` for `Shannon`) to `block_capabilities`, keeps `block_steady_state` identical by first-order certainty equivalence, and applies `apply_information` inside `block_jacobian` **before** general-equilibrium closure:

```@example ext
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
econ_att = with_information(econ, :buffer_hh => att)
ss_att = steady_state(econ_att; tol=1e-10)
sol_att = solve(econ_att, SSJ(; T_horizon=30, n_reduced=8); ss=ss_att)
report(irf(sol_att, 10))
```

### Custom Information Costs

`AbstractInformationCost` lets extensions parameterize non-Shannon cost functionals passed via `Shannon(; capacity=..., cost_fn=MyCost())` (default: `ShannonEntropy()`):

```julia
struct TsallisCost <: AbstractInformationCost
    q::Float64
end

sh_tsallis = Shannon(capacity=1.0, cost_fn=TsallisCost(1.5))
```

## Custom Stochastic Processes

Built-in `@agent` shock processes (`Rouwenhorst`, `Tauchen`, `DiscreteMarkov`, `UniformProcess`, `PoissonJump`) [rouwenhorst1995, tauchen1986, achdou_etal2022](@cite) all lower through one open generic function: `discretize_process(p::AbstractStochasticProcess)`. Returning an `IncomeProcess{Float64}(transition, states, stationary_dist, :tag)` enables discrete-time `@agent` blocks; returning `CTPoissonIncome{Float64}(states, rates)` enables continuous-time HJB–KFE `@agent` blocks. Once `discretize_process` is defined, `e ~ MyProcess(...)` works natively inside `@agent @shocks`, enters the closed-form CRRA endogenous-grid fast path, and closes directly inside `Economy` with `SSJ`:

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

regime_hh = @agent RegimeHousehold begin
    @time discrete infinite
    @inputs r, w
    @outputs A, C
    @parameters begin
        beta = 0.98
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 400.0] grid=GeometricGrid(60)
    end
    @shocks begin
        e ~ TwoStateRegimeProcess(0.7, 1.3, 0.9)
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end

econ_regime = Economy(firms_blk, regime_hh, mkt_blk;
    name=:regime_aiyagari,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns  => [:K],
        :ge_targets   => [:asset_mkt],
        :ge_shocks    => [:Z],
        :ge_exogenous => Dict(:Z => 1.0),
        :ge_bounds    => (5.0, 80.0),
        :shock_rho    => 0.95,
        :shock_sigma  => 0.007,
    ])
ss_regime = steady_state(econ_regime; tol=1e-9, max_iter=80)
report(ss_regime)
```

```@example ext
sol_regime = solve(econ_regime, SSJ(; T_horizon=24, n_reduced=8); ss=ss_regime)
report(irf(sol_regime, 8))
```

## Custom Discretization Grids

Built-in grids (`DoubleExpGrid`, `GeometricGrid`, `UniformGrid`, `PowerGrid`) lower through `build_grid(g::AbstractGrid, lb::Real, ub::Real) -> Vector{Float64}`. External packages can define custom node distributions—such as Chebyshev–Lobatto, piecewise-refined, or adaptive quantile grids—by subtyping `AbstractGrid` and implementing `build_grid` for direct use inside custom `AbstractAgentBlock` solvers and `HAGrid` workflows:

```julia
struct ChebyshevNodeGrid <: AbstractGrid
    n::Int
end

function MacroEconometricModels.build_grid(g::ChebyshevNodeGrid, lb::Real, ub::Real)
    lo, hi = Float64(lb), Float64(ub)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return Float64[mid - half * cos(pi * (i - 1) / (g.n - 1)) for i in 1:g.n]
end
```

## Custom Compiler Passes

`compile(econ; passes=...)` executes an ordered vector of `AbstractIRPass` instances over the mutable compiler state (`st.parameters`, `st.variables`, `st.shocks`, `st.equations`, `st.constraints`, `st.information`, `st.steady_state_exprs`, `st.calibrations`) before lowering to the internal `TapeKernel`. External packages can implement static lint checks, domain-specific normalizations, or equation-tagging passes by subtyping `AbstractIRPass`, defining `MacroEconometricModels.run_pass(pass::MyPass, st)` returning `st`, and splicing the pass into `MacroEconometricModels.default_passes(econ.ir)`. If a custom pass vector omits `MacroEconometricModels.DependencyAndSparsityPass()`, `compile` runs it before bytecode generation so sparsity and parameter partitions remain valid:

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
        :is => y[t] = 𝔼[y[t + 1]] - (i_nom[t] - 𝔼[π_inf[t + 1]]) + a[t]
        :pc => π_inf[t] = β * 𝔼[π_inf[t + 1]] + κ * y[t]
        :tr => i_nom[t] = φ_π * π_inf[t]
        :ar => a[t] = ρ_a * a[t - 1] + ε_a[t]
    end
end

audit = EquationLabelAuditPass([:is, :pc, :tr], Symbol[])
base_passes = MacroEconometricModels.default_passes(mini_nk.ir)
custom_passes = AbstractIRPass[base_passes[1], audit, base_passes[2:end]...]
ce_custom = compile(mini_nk; passes=custom_passes)
report(ce_custom)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Macro Modeling Language](@ref dsl_overview), [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Labor Search Economies](@ref search_matching_labor), [Sovereign Default Pricing](@ref sovereign_default), [Continuous-Time HJB-KFE Economies](@ref continuous_time_ha), [Linear-Quadratic-Gaussian Attention](@ref lqg_rational_inattention), [Structural Macroeconomics API](@ref api_structural).

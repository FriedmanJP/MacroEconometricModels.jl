# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Typed solver specifications (`EGM`, `TwoAssetEGM`, `DCEGM`, `HowardVFI`,
`UpwindHJB`, `LifeCycleEGM`, `SSJ`, `Reiter`, `KrusellSmith`, `Perturbation`,
`Projection`, `PFI`, `VFI`, `RationalInattention`), strict trait-dispatched
lifecycle verbs (`steady_state`, `solve`, `transition`) on multi-block / agent
[`Economy`](@ref)s, and sequence-space heterogeneous-agent OccBin (`DSL-03`, #999).
"""

# =============================================================================
# 14 Typed Solver Structs (<: AbstractSolver)
# =============================================================================

"""
    EGM(; max_iter=1000, tol=1e-10) <: AbstractSolver

One-asset Endogenous Grid Method stationary household solver (Carroll 2006).

# Fields
- `max_iter::Int`: maximum policy-iteration steps (`default = 1000`).
- `tol::Float64`: convergence tolerance on policy sup-norm change (`default = 1e-10`).

# See Also
[`AbstractSolver`](@ref), [`TwoAssetEGM`](@ref), [`DiscreteHAAgentBlock`](@ref)
"""
struct EGM <: AbstractSolver
    max_iter::Int
    tol::Float64
    EGM(; max_iter::Int=1000, tol::Real=1e-10) = new(max_iter, Float64(tol))
end

"""
    TwoAssetEGM(; max_iter=500, tol=1e-7, howard_steps=10) <: AbstractSolver

Two-asset nested Endogenous Grid Method stationary household solver.

# Fields
- `max_iter::Int`: maximum outer policy-iteration steps (`default = 500`).
- `tol::Float64`: convergence tolerance on policy updates (`default = 1e-7`).
- `howard_steps::Int`: Howard policy-evaluation acceleration steps per Bellman update (`default = 10`).

# See Also
[`AbstractSolver`](@ref), [`EGM`](@ref), [`DiscreteHAAgentBlock`](@ref)
"""
struct TwoAssetEGM <: AbstractSolver
    max_iter::Int
    tol::Float64
    howard_steps::Int
    TwoAssetEGM(; max_iter::Int=500, tol::Real=1e-7, howard_steps::Int=10) =
        new(max_iter, Float64(tol), howard_steps)
end

"""
    DCEGM(; max_iter=1000, tol=1e-8) <: AbstractSolver

Discrete-Continuous Endogenous Grid Method solver (Iskhakov et al. 2017) with
upper-envelope pruning over non-concave value functions.

# Fields
- `max_iter::Int`: maximum backward/stationary iteration steps (`default = 1000`).
- `tol::Float64`: convergence tolerance on value and policy updates (`default = 1e-8`).

# See Also
[`AbstractSolver`](@ref), [`DCEGMAgentBlock`](@ref), [`EGM`](@ref)
"""
struct DCEGM <: AbstractSolver
    max_iter::Int
    tol::Float64
    DCEGM(; max_iter::Int=1000, tol::Real=1e-8) = new(max_iter, Float64(tol))
end

"""
    HowardVFI(; max_iter=1000, tol=1e-8, howard_steps=20) <: AbstractSolver

Howard-accelerated Value Function Iteration stationary agent solver for general
non-convex dynamic programming blocks.

# Fields
- `max_iter::Int`: maximum Bellman iteration steps (`default = 1000`).
- `tol::Float64`: convergence tolerance on value-function sup-norm change (`default = 1e-8`).
- `howard_steps::Int`: number of fixed-policy Howard improvement steps per maximization (`default = 20`).

# See Also
[`AbstractSolver`](@ref), [`VFI`](@ref), [`LumpyFirmAgentBlock`](@ref)
"""
struct HowardVFI <: AbstractSolver
    max_iter::Int
    tol::Float64
    howard_steps::Int
    HowardVFI(; max_iter::Int=1000, tol::Real=1e-8, howard_steps::Int=20) =
        new(max_iter, Float64(tol), howard_steps)
end

"""
    UpwindHJB(; max_iter=500, tol=1e-8, dt=1000.0) <: AbstractSolver

Implicit upwind finite-difference HJB-KFE continuous-time solver
(Achdou et al. 2022).

# Fields
- `max_iter::Int`: maximum implicit HJB iteration steps (`default = 500`).
- `tol::Float64`: convergence tolerance on value-function residuals (`default = 1e-8`).
- `dt::Float64`: implicit pseudo-time step size (`default = 1000.0`).

# See Also
[`AbstractSolver`](@ref), [`ContinuousTimeAgentBlock`](@ref), [`PoissonJump`](@ref)
"""
struct UpwindHJB <: AbstractSolver
    max_iter::Int
    tol::Float64
    dt::Float64
    UpwindHJB(; max_iter::Int=500, tol::Real=1e-8, dt::Real=1000.0) =
        new(max_iter, Float64(tol), Float64(dt))
end

"""
    LifeCycleEGM(; max_iter=200, tol=1e-8) <: AbstractSolver

Finite-age backward-induction life-cycle overlapping-generations EGM solver.

# Fields
- `max_iter::Int`: maximum outer equilibrium iteration steps (`default = 200`).
- `tol::Float64`: convergence tolerance on aggregate market-clearing residuals (`default = 1e-8`).

# See Also
[`AbstractSolver`](@ref), [`LifeCycleAgentBlock`](@ref), [`EGM`](@ref)
"""
struct LifeCycleEGM <: AbstractSolver
    max_iter::Int
    tol::Float64
    LifeCycleEGM(; max_iter::Int=200, tol::Real=1e-8) = new(max_iter, Float64(tol))
end

"""
    SSJ(; T_horizon=300, n_reduced=30, unknowns=Symbol[], targets=Symbol[],
          shocks=Symbol[], eps=1e-4, endogenous_gain=true,
          ri_tol=1e-6, ri_max_iter=25) <: AbstractSolver

Sequence-Space Jacobian general-equilibrium dynamics solver (Auclert et al.
2021) with Ho-Kalman state-space realization and endogenous-gain rational
inattention fixed-point closure.

# Fields
- `T_horizon::Int`: sequence-space truncation horizon (`T_horizon >= 2`, `default = 300`).
- `n_reduced::Int`: reduced state dimension for the Ho-Kalman realization (`n_reduced >= 1`, `default = 30`).
- `unknowns::Vector{Symbol}`: general-equilibrium unknown aggregate paths solved to clear `targets` (`default = Symbol[]`).
- `targets::Vector{Symbol}`: market-clearing target output ports driven to zero (`default = Symbol[]`).
- `shocks::Vector{Symbol}`: exogenous aggregate shock input ports (`default = Symbol[]`).
- `eps::Float64`: finite-difference step size passed to [`economy_ssj_jacobian`](@ref) (`default = 1e-4`).
- `endogenous_gain::Bool`: iterate the endogenous-gain general-equilibrium rational-inattention fixed point when a block carries [`Shannon`](@ref) (`default = true`).
- `ri_tol::Float64`: convergence tolerance for the endogenous-gain outer fixed point (`default = 1e-6`).
- `ri_max_iter::Int`: maximum outer iterations for the endogenous-gain fixed point (`default = 25`).

# See Also
[`AbstractSolver`](@ref), [`SSJEconomySolution`](@ref), [`economy_ssj_jacobian`](@ref)
"""
struct SSJ <: AbstractSolver
    T_horizon::Int
    n_reduced::Int
    unknowns::Vector{Symbol}
    targets::Vector{Symbol}
    shocks::Vector{Symbol}
    eps::Float64
    endogenous_gain::Bool
    ri_tol::Float64
    ri_max_iter::Int
    function SSJ(;
        T_horizon::Int=300,
        n_reduced::Int=30,
        unknowns::AbstractVector{Symbol}=Symbol[],
        targets::AbstractVector{Symbol}=Symbol[],
        shocks::AbstractVector{Symbol}=Symbol[],
        eps::Real=1e-4,
        endogenous_gain::Bool=true,
        ri_tol::Real=1e-6,
        ri_max_iter::Int=25,
    )
        T_horizon >= 2 || throw(ArgumentError("SSJ: T_horizon must be >= 2, got $T_horizon."))
        n_reduced >= 1 || throw(ArgumentError("SSJ: n_reduced must be >= 1, got $n_reduced."))
        ri_tol > 0 || throw(ArgumentError("SSJ: ri_tol must be > 0."))
        ri_max_iter >= 1 || throw(ArgumentError("SSJ: ri_max_iter must be >= 1."))
        new(T_horizon, n_reduced, collect(Symbol, unknowns), collect(Symbol, targets),
            collect(Symbol, shocks), Float64(eps), endogenous_gain, Float64(ri_tol), ri_max_iter)
    end
end

"""
    Reiter(; n_reduced=30, hh_solver=:egm, distribution=:young, n_moments=3, n_quad=4) <: AbstractSolver

Reiter (2009) and Winberry (2018) distribution-projection perturbation solver
for heterogeneous-agent economies with aggregate shocks.

# Fields
- `n_reduced::Int`: reduced basis dimension for distribution projection (`default = 30`).
- `hh_solver::Symbol`: stationary household policy solver token, e.g., `:egm` (`default = :egm`).
- `distribution::Symbol`: distribution representation (`:young` histogram or `:winberry` parametric density, `default = :young`).
- `n_moments::Int`: number of parametric density moments when `distribution=:winberry` (`default = 3`).
- `n_quad::Int`: Gauss-Legendre quadrature nodes per state dimension (`default = 4`).

# See Also
[`AbstractSolver`](@ref), [`HasReiter`](@ref), [`HasWinberry`](@ref), [`SSJ`](@ref)
"""
struct Reiter <: AbstractSolver
    n_reduced::Int
    hh_solver::Symbol
    distribution::Symbol
    n_moments::Int
    n_quad::Int
    Reiter(; n_reduced::Int=30, hh_solver::Symbol=:egm, distribution::Symbol=:young,
           n_moments::Int=3, n_quad::Int=4) =
        new(n_reduced, hh_solver, distribution, n_moments, n_quad)
end

"""
    KrusellSmith(; T_sim=11000, T_burn=1000, max_outer=20, seed=1234) <: AbstractSolver

Krusell & Smith (1998) simulation-based perceived-law-of-motion solver for
one-asset heterogeneous-agent economies with aggregate risk.

# Fields
- `T_sim::Int`: total simulated aggregate periods per outer iteration (`default = 11000`).
- `T_burn::Int`: initial burn-in periods discarded before law-of-motion regression (`default = 1000`).
- `max_outer::Int`: maximum outer fixed-point iterations over perceived law-of-motion coefficients (`default = 20`).
- `seed::Int`: deterministic random-number seed for aggregate shock simulation (`default = 1234`).

# See Also
[`AbstractSolver`](@ref), [`Reiter`](@ref), [`SSJ`](@ref)
"""
struct KrusellSmith <: AbstractSolver
    T_sim::Int
    T_burn::Int
    max_outer::Int
    seed::Int
    KrusellSmith(; T_sim::Int=11000, T_burn::Int=1000, max_outer::Int=20, seed::Int=1234) =
        new(T_sim, T_burn, max_outer, seed)
end

"""
    Perturbation(; order=1, method=:gensys) <: AbstractSolver

Local rational-expectations perturbation solver (order 1–3; Sims 2002,
Klein 2000, and Schmitt-Grohé & Uribe 2004).

# Fields
- `order::Int`: Taylor approximation order in `{1, 2, 3}` (`default = 1`).
- `method::Symbol`: first-order linear solver backend such as `:gensys`, `:klein`, or `:blanchard_kahn` (`default = :gensys`).

# See Also
[`AbstractSolver`](@ref), [`HasPerturbation`](@ref), [`linearize`](@ref)
"""
struct Perturbation <: AbstractSolver
    order::Int
    method::Symbol
    function Perturbation(; order::Int=1, method::Symbol=:gensys)
        order in (1, 2, 3) || throw(ArgumentError("Perturbation: order must be 1, 2, or 3, got $order."))
        new(order, method)
    end
end

"""
    Projection(; degree=5, max_iter=500, tol=1e-8) <: AbstractSolver

Global Chebyshev projection collocation solver (Judd 1998) for nonlinear
representative-agent structural economies.

# Fields
- `degree::Int`: Chebyshev polynomial approximation degree (`default = 5`).
- `max_iter::Int`: maximum nonlinear collocation solver iterations (`default = 500`).
- `tol::Float64`: convergence tolerance on collocation residuals (`default = 1e-8`).

# See Also
[`AbstractSolver`](@ref), [`PFI`](@ref), [`VFI`](@ref)
"""
struct Projection <: AbstractSolver
    degree::Int
    max_iter::Int
    tol::Float64
    Projection(; degree::Int=5, max_iter::Int=500, tol::Real=1e-8) =
        new(degree, max_iter, Float64(tol))
end

"""
    PFI(; degree=5, damping=1.0, max_iter=500, tol=1e-8) <: AbstractSolver

Global Policy Function Iteration / time-iteration solver (Coleman 1990) for
nonlinear representative-agent economies.

# Fields
- `degree::Int`: Chebyshev polynomial basis degree per state dimension (`default = 5`).
- `damping::Float64`: relaxation weight in `(0, 1]` applied to policy updates (`default = 1.0`).
- `max_iter::Int`: maximum time-iteration steps (`default = 500`).
- `tol::Float64`: convergence tolerance on policy-coefficient sup-norm change (`default = 1e-8`).

# See Also
[`AbstractSolver`](@ref), [`Projection`](@ref), [`VFI`](@ref)
"""
struct PFI <: AbstractSolver
    degree::Int
    damping::Float64
    max_iter::Int
    tol::Float64
    PFI(; degree::Int=5, damping::Real=1.0, max_iter::Int=500, tol::Real=1e-8) =
        new(degree, Float64(damping), max_iter, Float64(tol))
end

"""
    VFI(; max_iter=500, tol=1e-8, howard_steps=20) <: AbstractSolver

Global Bellman Value Function Iteration solver (Howard 1960) for nonlinear
representative-agent structural economies.

# Fields
- `max_iter::Int`: maximum Bellman iteration steps (`default = 500`).
- `tol::Float64`: convergence tolerance on value-function updates (`default = 1e-8`).
- `howard_steps::Int`: Howard policy-evaluation acceleration steps per maximization (`default = 20`).

# See Also
[`AbstractSolver`](@ref), [`HowardVFI`](@ref), [`PFI`](@ref)
"""
struct VFI <: AbstractSolver
    max_iter::Int
    tol::Float64
    howard_steps::Int
    VFI(; max_iter::Int=500, tol::Real=1e-8, howard_steps::Int=20) =
        new(max_iter, Float64(tol), howard_steps)
end

"""
    RationalInattention(; strategic_complementarity=0.85, horizon=40,
                          method=:water_filling, ma_trunc=40,
                          tol=1e-8, max_iter=200, anderson_m=5) <: AbstractSolver

Linear-quadratic-Gaussian and general-equilibrium Rational Inattention solver
(Sims 2003; Maćkowiak & Wiederholt 2009, 2015; Afrouzi & Yang 2021; Miao, Wu &
Young 2022).

# Fields
- `strategic_complementarity::Union{Float64,Vector{Float64}}`: scalar or length-`K` vector of general-equilibrium strategic complementarity parameters for standalone multi-block RI problems (`default = 0.85`).
- `horizon::Int`: impulse-response truncation horizon (`default = 40`).
- `method::Symbol`: inner RI Kalman algorithm (`:water_filling` or `:logdet_barrier`, `default = :water_filling`).
- `ma_trunc::Int`: moving-average horizon ``L`` for multivariate general-equilibrium RI economies (`default = 40`).
- `tol::Float64`: outer GE fixed-point convergence tolerance (`default = 1e-8`).
- `max_iter::Int`: maximum outer GE fixed-point iterations (`default = 200`).
- `anderson_m::Int`: Anderson acceleration history depth (`default = 5`).

# See Also
[`AbstractSolver`](@ref), [`HasRationalInattention`](@ref), [`extract_lqg_ri`](@ref),
[`GERISolution`](@ref), [`DispersedInfo`](@ref)
"""
struct RationalInattention <: AbstractSolver
    strategic_complementarity::Union{Float64,Vector{Float64}}
    horizon::Int
    method::Symbol
    ma_trunc::Int
    tol::Float64
    max_iter::Int
    anderson_m::Int

    function RationalInattention(
        sc::Union{Float64,Vector{Float64}},
        horizon::Int,
        method::Symbol,
        ma_trunc::Int,
        tol::Float64,
        max_iter::Int,
        anderson_m::Int,
    )
        method in (:water_filling, :logdet_barrier) || throw(ArgumentError(
            "RationalInattention: `method` must be :water_filling or :logdet_barrier, got :$method."))
        ma_trunc >= 8 || throw(ArgumentError("RationalInattention: `ma_trunc` must be >= 8."))
        tol > 0 || throw(ArgumentError("RationalInattention: `tol` must be > 0."))
        max_iter >= 1 || throw(ArgumentError("RationalInattention: `max_iter` must be >= 1."))
        anderson_m >= 0 || throw(ArgumentError("RationalInattention: `anderson_m` must be >= 0."))
        return new(sc, horizon, method, ma_trunc, tol, max_iter, anderson_m)
    end

    function RationalInattention(;
        strategic_complementarity::Union{Real,AbstractVector{<:Real}}=0.85,
        horizon::Int=40,
        method::Symbol=:water_filling,
        ma_trunc::Int=40,
        tol::Real=1e-8,
        max_iter::Int=200,
        anderson_m::Int=5,
    )
        sc_val = strategic_complementarity isa Real ?
                 Float64(strategic_complementarity) :
                 Float64[Float64(x) for x in strategic_complementarity]
        return RationalInattention(
            sc_val, horizon, method, ma_trunc, Float64(tol), max_iter, anderson_m)
    end
end

solve(prob::RationalInattentionProblem, ::RationalInattention; kwargs...) =
    solve_ri_kalman(prob; kwargs...)
solve(prob::MultiBlockRIProblem, ::RationalInattention; kwargs...) =
    solve(prob; kwargs...)

# =============================================================================
# Unified Multi-Block / Agent Result Containers
# =============================================================================

"""
    MultiBlockSteadyState{T<:AbstractFloat, E<:Economy} <: AbstractSteadyState

Stationary general-equilibrium steady state of a composable multi-block or
heterogeneous-agent [`Economy`](@ref).

# Fields
- `aggregates::Dict{Symbol,T}`: equilibrium steady-state values of all aggregate DAG variables.
- `prices::Dict{Symbol,T}`: equilibrium steady-state values of market-clearing prices/unknowns.
- `block_states::Dict{Symbol,Any}`: per-block internal steady-state objects (e.g., `HASteadyState` for agent blocks) keyed by block name.
- `params::Dict{Symbol,T}`: parameter values at which the steady state was evaluated.
- `residual_norm::T`: sup-norm of the general-equilibrium market-clearing residuals at convergence.
- `converged::Bool`: `true` if the steady-state root-finder converged within tolerance.
- `economy::E`: reference to the parent [`Economy`](@ref).

# See Also
[`EconomySteadyState`](@ref), [`SSJEconomySolution`](@ref), [`economy_steady_state`](@ref)
"""
struct MultiBlockSteadyState{T<:AbstractFloat, E<:Economy} <: AbstractSteadyState
    aggregates::Dict{Symbol,T}
    prices::Dict{Symbol,T}
    block_states::Dict{Symbol,Any}
    params::Dict{Symbol,T}
    residual_norm::T
    converged::Bool
    economy::E
end

function Base.getindex(ss::MultiBlockSteadyState, s::Symbol)
    haskey(ss.aggregates, s) && return ss.aggregates[s]
    haskey(ss.prices, s) && return ss.prices[s]
    throw(KeyError(s))
end

function Base.show(io::IO, ss::MultiBlockSteadyState)
    print(io, "MultiBlockSteadyState(:", ss.economy.name,
          ", n_blocks=", length(ss.economy.blocks),
          ", residual_norm=", Printf.@sprintf("%.2e", ss.residual_norm),
          ", converged=", ss.converged, ")")
end

hand_to_mouth(ge::CTTwoAssetGE; kwargs...) = hand_to_mouth(ge.solution; kwargs...)
ceiling_mass(ge::CTTwoAssetGE) = ceiling_mass(ge.solution)

function _extract_unique_block_state(ss::MultiBlockSteadyState, ::Type{S},
                                     block::Union{Nothing,Symbol}, fn_name::String) where {S}
    if block !== nothing
        haskey(ss.block_states, block) || throw(ArgumentError(
            "$fn_name: block `:$block` not found in `ss.block_states` (keys: $(sort!(collect(keys(ss.block_states)))))."))
        st = ss.block_states[block]
        st isa S || throw(ArgumentError(
            "$fn_name: `ss.block_states[:$block]` has type $(typeof(st)), expected $S."))
        return st::S
    end
    matches = S[v for v in values(ss.block_states) if v isa S]
    length(matches) == 1 && return matches[1]
    isempty(matches) && throw(ArgumentError(
        "$fn_name: no `$S` entry found in `ss.block_states` for economy `:$(ss.economy.name)`."))
    throw(ArgumentError(
        "$fn_name: multiple `$S` blocks in `ss.block_states`; pass `block=:name` to disambiguate."))
end

function ha_grid_diagnostics(ss::MultiBlockSteadyState;
                             block::Union{Nothing,Symbol}=nothing, kwargs...)
    ha_ss = _extract_unique_block_state(ss, HASteadyState, block, "ha_grid_diagnostics")
    return ha_grid_diagnostics(ha_ss; kwargs...)
end

function simulate_panel(ss::MultiBlockSteadyState;
                        block::Union{Nothing,Symbol}=nothing,
                        N_agents::Int=1000,
                        n_periods::Int=100,
                        rng=Random.default_rng(),
                        seed::Union{Integer,Nothing}=nothing)
    ha_ss = _extract_unique_block_state(ss, HASteadyState, block, "simulate_panel")
    return simulate_panel(ha_ss; N_agents=N_agents, n_periods=n_periods, rng=rng, seed=seed)
end

function hand_to_mouth(ss::MultiBlockSteadyState;
                       block::Union{Nothing,Symbol}=nothing, kwargs...)
    st = _extract_unique_block_state(
        ss, Union{CTTwoAssetGE,CTTwoAssetSolution}, block, "hand_to_mouth")
    return hand_to_mouth(st; kwargs...)
end

function ceiling_mass(ss::MultiBlockSteadyState;
                      block::Union{Nothing,Symbol}=nothing)
    st = _extract_unique_block_state(
        ss, Union{CTTwoAssetGE,CTTwoAssetSolution}, block, "ceiling_mass")
    return ceiling_mass(st)
end

function estimate_winberry(ss::MultiBlockSteadyState;
                           block::Union{Nothing,Symbol}=nothing, kwargs...)
    ha_ss = _extract_unique_block_state(ss, HASteadyState, block, "estimate_winberry")
    return estimate_winberry(ha_ss; kwargs...)
end

"""
    SSJEconomySolution{T<:AbstractFloat, E<:Economy} <: AbstractStructuralSolution

First-order sequence-space general-equilibrium dynamics solution of any
multi-block or heterogeneous-agent [`Economy`](@ref) (including external custom
[`AbstractAgentBlock`](@ref)s and mixed `Household + Firm + Bank` DAGs),
carrying both exact sequence-space Jacobians `(H_U, H_Z, G_U, total_J)` and a
multi-variable Ho-Kalman reduced state-space realization supporting `irf`,
`fevd`, and `simulate`.

# Fields
- `economy::E`: parent [`Economy`](@ref) that was solved.
- `steady_state::MultiBlockSteadyState{T,E}`: stationary general-equilibrium steady state around which Jacobians are evaluated.
- `unknowns::Vector{Symbol}`: aggregate general-equilibrium unknown port symbols.
- `targets::Vector{Symbol}`: market-clearing target output symbols.
- `shocks::Vector{Symbol}`: aggregate exogenous shock symbols.
- `T_horizon::Int`: sequence-space truncation horizon.
- `H_U::Matrix{T}`: stacked `(n_targets * T_horizon) × (n_unknowns * T_horizon)` Jacobian of targets with respect to unknowns.
- `H_Z::Matrix{T}`: stacked `(n_targets * T_horizon) × (n_shocks * T_horizon)` Jacobian of targets with respect to shocks.
- `G_U::Matrix{T}`: general-equilibrium impulse-response mapping ``G_U = -H_U^{-1} H_Z``.
- `total_J::Dict{Tuple{Symbol,Symbol},Matrix{T}}`: DAG-composed total `T_horizon × T_horizon` Jacobians keyed by `(output, input)`.
- `G1::Matrix{T}`: reduced Ho-Kalman state transition matrix.
- `impact::Matrix{T}`: reduced Ho-Kalman shock impact matrix.
- `C_obs::Matrix{T}`: reduced Ho-Kalman observation loading matrix.
- `D_obs::Matrix{T}`: reduced Ho-Kalman contemporaneous shock feedthrough matrix.
- `obs_names::Vector{String}`: ordered observable variable names.
- `shock_names::Vector{String}`: ordered aggregate shock names.
- `eigenvalues::Vector{ComplexF64}`: eigenvalues of `G1`.
- `eu::Vector{Int}`: existence and uniqueness indicator pair (`[1, 1]` for determinate stability).
- `explained_variance::T`: fraction of Hankel singular-value energy captured by the reduced state dimension.
- `irf_paths::Dict{Symbol,Dict{Symbol,Vector{T}}}`: exact sequence-space IRF paths indexed as `irf_paths[shock][variable]`.

# See Also
[`SSJ`](@ref), [`MultiBlockSteadyState`](@ref), [`EconomyTransition`](@ref)
"""
struct SSJEconomySolution{T<:AbstractFloat, E<:Economy} <: AbstractStructuralSolution
    economy::E
    steady_state::MultiBlockSteadyState{T,E}
    unknowns::Vector{Symbol}
    targets::Vector{Symbol}
    shocks::Vector{Symbol}
    T_horizon::Int
    H_U::Matrix{T}
    H_Z::Matrix{T}
    G_U::Matrix{T}
    total_J::Dict{Tuple{Symbol,Symbol},Matrix{T}}
    G1::Matrix{T}
    impact::Matrix{T}
    C_obs::Matrix{T}
    D_obs::Matrix{T}
    obs_names::Vector{String}
    shock_names::Vector{String}
    eigenvalues::Vector{ComplexF64}
    eu::Vector{Int}
    explained_variance::T
    irf_paths::Dict{Symbol,Dict{Symbol,Vector{T}}}
end

function Base.getproperty(sol::SSJEconomySolution, s::Symbol)
    s === :variables && return copy(getfield(sol, :obs_names))
    return getfield(sol, s)
end
Base.propertynames(sol::SSJEconomySolution, private::Bool=false) =
    (fieldnames(typeof(sol))..., :variables)

nvars(sol::SSJEconomySolution) = length(sol.obs_names)
nshocks(sol::SSJEconomySolution) = length(sol.shock_names)
is_determined(sol::SSJEconomySolution) = sol.eu == [1, 1]
is_stable(sol::SSJEconomySolution) = isempty(sol.eigenvalues) || maximum(abs, sol.eigenvalues) <= 1.0 + 1e-6

function Base.show(io::IO, sol::SSJEconomySolution)
    print(io, "SSJEconomySolution(:", sol.economy.name,
          ", T_horizon=", sol.T_horizon,
          ", n_obs=", length(sol.obs_names),
          ", n_shocks=", length(sol.shock_names),
          ", n_reduced=", size(sol.G1, 1), ")")
end

function irf(sol::SSJEconomySolution{T}, horizon::Int;
             ci_method::Symbol=:none, kwargs...) where {T<:AbstractFloat}
    horizon > 0 || throw(ArgumentError("irf: horizon must be positive, got $horizon."))
    validate_option(ci_method, "ci_method", (:none,))
    G1 = sol.G1
    B = sol.impact
    C = sol.C_obs
    D = sol.D_obs
    n_state = size(G1, 1)
    n_out = size(C, 1)
    n_shk = size(B, 2)
    point = zeros(T, horizon, n_out, n_shk)
    Gpow = Matrix{T}(I, n_state, n_state)
    for h in 1:horizon
        Yh = h == 1 ? D : (C * (Gpow * B))
        if h >= 2
            Gpow = Gpow * G1
        end
        for j in 1:n_shk
            point[h, :, j] = Yh[:, j]
        end
    end
    return ImpulseResponse{T}(point, zeros(T, horizon, n_out, n_shk),
                              zeros(T, horizon, n_out, n_shk), horizon,
                              copy(sol.obs_names), copy(sol.shock_names), ci_method)
end

fevd(sol::SSJEconomySolution, horizon::Int; kwargs...) =
    _fevd_from_irf(irf(sol, horizon; kwargs...))

function simulate(sol::SSJEconomySolution{T}, T_periods::Int;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing,
                  shock_draws::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                  kwargs...) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    T_periods > 0 || throw(ArgumentError("simulate: T_periods must be positive, got $T_periods."))
    G1 = sol.G1
    B = sol.impact
    C = sol.C_obs
    D = sol.D_obs
    n_state = size(G1, 1)
    n_out = size(C, 1)
    n_shk = size(B, 2)
    eps = if shock_draws === nothing
        randn(rng, T, T_periods, n_shk)
    else
        size(shock_draws) == (T_periods, n_shk) || throw(DimensionMismatch(
            "simulate: shock_draws must be $(T_periods)×$(n_shk), got $(size(shock_draws))."))
        Matrix{T}(shock_draws)
    end
    x = zeros(T, n_state)
    Y = zeros(T, T_periods, n_out)
    for t in 1:T_periods
        et = @view eps[t, :]
        yt = C * x + D * et
        Y[t, :] = yt
        x = G1 * x + B * et
    end
    return Y
end

"""
    EconomyTransition{T<:AbstractFloat, E<:Economy} <: AbstractTransition

Deterministic perfect-foresight / MIT transition path of a multi-block or
heterogeneous-agent [`Economy`](@ref).

# Fields
- `economy::E`: parent [`Economy`](@ref) simulated along the transition path.
- `steady_state::MultiBlockSteadyState{T,E}`: initial and terminal stationary general-equilibrium steady state.
- `paths::Dict{Symbol,Vector{T}}`: length-`T_periods` equilibrium paths of aggregate variables keyed by symbol.
- `shocks::Dict{Symbol,Vector{T}}`: length-`T_periods` exogenous shock paths keyed by shock symbol.
- `T_periods::Int`: number of transition periods simulated.
- `max_residual::T`: maximum absolute market-clearing residual across all targets and periods.
- `converged::Bool`: `true` if the transition solver met the residual tolerance.
- `native::Any`: optional backend-specific transition diagnostics or underlying path object.

# See Also
[`MultiBlockSteadyState`](@ref), [`SSJEconomySolution`](@ref), [`transition`](@ref)
"""
struct EconomyTransition{T<:AbstractFloat, E<:Economy} <: AbstractTransition
    economy::E
    steady_state::MultiBlockSteadyState{T,E}
    paths::Dict{Symbol,Vector{T}}
    shocks::Dict{Symbol,Vector{T}}
    T_periods::Int
    max_residual::T
    converged::Bool
    native::Any
end

function Base.show(io::IO, tr::EconomyTransition)
    print(io, "EconomyTransition(:", tr.economy.name,
          ", T=", tr.T_periods,
          ", max_residual=", Printf.@sprintf("%.2e", tr.max_residual),
          ", converged=", tr.converged, ")")
end

# =============================================================================
# Metadata & Parameter Extraction Helpers for Multi-Block Economies
# =============================================================================

function _econ_meta_dict(econ::Economy)
    return Dict{Symbol,Any}(econ.ir.metadata...)
end

function _econ_all_params(econ::Economy, extra::AbstractDict=Dict{Symbol,Float64}())
    all_p = Dict{Symbol,Float64}()
    for p in econ.ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            all_p[p.name] = p.value
        end
    end
    for b in econ.blocks
        for (k, v) in block_parameters(b)
            all_p[Symbol(k)] = Float64(v)
        end
    end
    for (k, v) in extra
        all_p[Symbol(k)] = Float64(v)
    end
    return all_p
end

function _econ_unwrap_block(b::AbstractBlock)
    return b isa _AnyInfoBlock ? b.block : b
end

function _econ_ge_defaults(econ::Economy;
                           unknowns=nothing,
                           targets=nothing,
                           shocks=nothing,
                           exogenous=nothing,
                           initial_guess=nothing)
    meta = _econ_meta_dict(econ)
    U = unknowns !== nothing ? Symbol[unknowns...] :
        Symbol[get(meta, :ge_unknowns, Symbol[])...]
    G = targets !== nothing ? Symbol[targets...] :
        Symbol[get(meta, :ge_targets, Symbol[])...]
    Z = shocks !== nothing ? Symbol[shocks...] :
        Symbol[get(meta, :ge_shocks, Symbol[])...]
    exog = Dict{Symbol,Float64}()
    if haskey(meta, :ge_exogenous)
        for (k, v) in meta[:ge_exogenous]
            exog[Symbol(k)] = Float64(v)
        end
    end
    if exogenous !== nothing
        for (k, v) in exogenous
            exog[Symbol(k)] = Float64(v)
        end
    end
    guess = if initial_guess !== nothing
        Float64.(initial_guess)
    elseif haskey(meta, :ge_guess)
        Float64.(meta[:ge_guess])
    else
        nothing
    end
    bounds = get(meta, :ge_bounds, nothing)
    return (unknowns=U, targets=G, shocks=Z, exogenous=exog, guess=guess, bounds=bounds, meta=meta)
end

# =============================================================================
# Fast-Path Preset GE Steady-State & MIT Hooks (Open Multiple Dispatch on Block)
# =============================================================================

_preset_ge_steady_state(::AbstractBlock, ::Economy; kwargs...) = nothing
_preset_mit_transition(::AbstractBlock, ::Economy, ::MultiBlockSteadyState, ::Dict{Symbol,Vector{Float64}}; kwargs...) = nothing

function _preset_ge_steady_state(b::DiscreteHAAgentBlock{T}, econ::Economy;
                                 max_iter::Int=100, tol::Real=1e-6,
                                 hh_solver::Symbol=:egm,
                                 r_bounds=nothing, kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    p = copy(b.params)
    haskey(p, :alpha) || (p[:alpha] = T(0.36))
    haskey(p, :delta) || (p[:delta] = T(0.025))
    haskey(p, :Z) || (p[:Z] = one(T))
    haskey(p, :L) || (p[:L] = one(T))
    if b.grid.n_dims == 2
        haskey(p, :B_supply) || (p[:B_supply] = T(2.0))
        ss_ha = _two_asset_steady_state(b.individual, b.grid, b.income, p;
                                        max_iter=max_iter, tol=T(tol),
                                        hh_solver=hh_solver)
    else
        clr = b.model === :huggett ? _huggett_clearing() :
              _aiyagari_clearing(_default_cobb_douglas_price_fn)
        rb = r_bounds === nothing ?
             (b.model === :huggett ? (T(-0.05), one(T) / b.individual.beta - one(T) - T(1e-4)) : (T(-0.01), T(0.04))) :
             r_bounds
        ss_ha = _ha_steady_state(b.individual, b.grid, b.income,
                                 _default_cobb_douglas_price_fn, p;
                                 r_bounds=rb, max_iter=max_iter, tol=T(tol),
                                 hh_solver=hh_solver, clearing_fn=clr,
                                 distribution=b.distribution)
    end
    aggs = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in ss_ha.aggregates)
    prices = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in ss_ha.prices)
    merge!(aggs, prices)
    if !haskey(aggs, :C) && haskey(ss_ha.policies, :consumption)
        aggs[:C] = Float64(dot(vec(ss_ha.policies[:consumption]), vec(ss_ha.distribution)))
    end
    haskey(aggs, :Z) || (aggs[:Z] = Float64(get(p, :Z, one(T))))
    if b.model === :huggett
        aggs[:A] = Float64(get(ss_ha.aggregates, :A, zero(T)))
        aggs[:bond_mkt] = Float64(ss_ha.excess_demand)
    else
        aggs[:A] = Float64(get(ss_ha.aggregates, :A, get(ss_ha.aggregates, :K, zero(T))))
        aggs[:asset_mkt] = Float64(ss_ha.excess_demand)
        if b.individual.labor !== nothing
            L_val = Float64(get(ss_ha.aggregates, :L, one(T)))
            aggs[:L] = L_val
            aggs[:L_s] = L_val
            aggs[:labor_mkt] = 0.0
        end
    end
    b_states = Dict{Symbol,Any}(b.name => ss_ha)
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, b_states, _econ_all_params(econ),
        abs(Float64(ss_ha.excess_demand)), ss_ha.converged, econ)
end

function _preset_ge_steady_state(b::ContinuousTimeAgentBlock{T,CTAiyagari{T}}, econ::Economy;
                                 tol::Real=1e-6, max_iter::Int=100, kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    ss_ct = ct_steady_state(b.model; tol=T(tol), max_iter=max_iter,
                            hjb_tol=min(T(1e-6), T(tol) / T(100)))
    w_a = _ct_grid_weights(ss_ct.a)
    C_ss = Float64(sum(ss_ct.c .* ss_ct.g .* w_a))
    Y_ss = Float64(b.model.Z * ss_ct.K^b.model.alpha * ss_ct.L^(one(T) - b.model.alpha))
    aggs = Dict{Symbol,Float64}(
        :K => Float64(ss_ct.K), :A => Float64(ss_ct.K), :L => Float64(ss_ct.L),
        :C => C_ss, :Y => Y_ss, :Z => Float64(b.model.Z),
        :r => Float64(ss_ct.r), :w => Float64(ss_ct.w), :asset_mkt => 0.0)
    prices = Dict{Symbol,Float64}(:r => Float64(ss_ct.r), :w => Float64(ss_ct.w))
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(b.name => ss_ct), _econ_all_params(econ),
        0.0, ss_ct.converged, econ)
end

function _preset_ge_steady_state(b::ContinuousTimeAgentBlock{T,CTTwoAsset{T}}, econ::Economy;
                                 tol::Real=1e-4, max_iter::Int=60, kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    ge = ct_two_asset_ge(b.model; tol=T(tol), max_iter=max_iter,
                         hjb_tol=min(T(1e-6), T(tol) / T(100)))
    aggs = Dict{Symbol,Float64}(
        :K => Float64(ge.K), :A => Float64(ge.K), :B => Float64(ge.B),
        :C => Float64(_ct2_aggregate_C(ge.solution)),
        :L => Float64(ge.L), :Y => Float64(ge.Y), :Z => Float64(b.model.Z),
        :r_a => Float64(ge.r_a), :r_b => Float64(ge.r_b), :w => Float64(ge.w),
        :tau => Float64(ge.tau), :asset_mkt => 0.0, :bond_mkt => 0.0)
    prices = Dict{Symbol,Float64}(:r_a => Float64(ge.r_a), :r_b => Float64(ge.r_b), :w => Float64(ge.w))
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(b.name => ge), _econ_all_params(econ),
        0.0, ge.converged, econ)
end

function _eval_dag_with_agent_outputs(
    econ::Economy,
    agent_blk::AbstractBlock,
    expected_inputs::Dict{Symbol,Float64},
    agent_outputs::Dict{Symbol,Float64},
    exogenous::Dict{Symbol,Float64},
    all_p::Dict{Symbol,Float64},
)
    order = try
        validate_block_dag(econ.blocks)
    catch
        return nothing
    end
    vals = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in exogenous)
    for idx in order
        blk = econ.blocks[idx]
        ports = block_ports(blk)
        for inp in ports.inputs
            haskey(vals, inp) || return nothing
        end
        if _econ_unwrap_block(blk) === agent_blk
            for (k, v_exp) in expected_inputs
                if k in ports.inputs && abs(vals[k] - v_exp) >= 1e-6
                    return nothing
                end
            end
            for out in ports.outputs
                haskey(agent_outputs, out) || return nothing
                vals[out] = agent_outputs[out]
            end
        else
            inp_vals = Dict{Symbol,Float64}(inp => vals[inp] for inp in ports.inputs)
            out_vals = try
                block_steady_state(blk, inp_vals, all_p)
            catch
                return nothing
            end
            for out in ports.outputs
                haskey(out_vals, out) || return nothing
                vals[out] = Float64(out_vals[out])
            end
        end
    end
    return vals
end

function _preset_ge_steady_state(b::AgentBlock, econ::Economy;
                                 tol::Real=1e-6, max_iter::Int=100,
                                 r_bounds=nothing, kwargs...)
    ir = b.ir
    any(s -> s.discrete, ir.states) && return nothing
    n_cont = count(s -> !s.discrete, ir.states)
    ge = _econ_ge_defaults(econ)
    all_p = _econ_all_params(econ)

    # Bridge 2a: 1-asset `@time continuous` AgentBlock -> hoisted-LU `ct_steady_state`
    if ir.clock === :continuous && n_cont == 1 &&
       length(ge.unknowns) == 1 && length(ge.targets) == 1 && ge.unknowns[1] in (:K, :r)
        probe = _agent_solve_ct_hjb_ss(b, Dict{Symbol,Float64}(:r => 0.03, :w => 1.0), all_p;
                                       max_iter=5, tol=1e-3)
        probe.ct_model === nothing && return nothing
        m0 = probe.ct_model::CTAiyagari{Float64}
        m_ct = CTAiyagari{Float64}(
            get(all_p, :alpha, m0.alpha), m0.rho, m0.sigma,
            get(all_p, :delta, m0.delta),
            get(ge.exogenous, :Z, get(all_p, :Z, m0.Z)),
            m0.income, m0.a_min, m0.a_max, m0.I, m0.a_grid,
        )
        hjb_tol_eff = min(1e-6, Float64(tol) / 100.0)
        ss_ct = r_bounds === nothing ?
                ct_steady_state(m_ct; tol=Float64(tol), max_iter=max_iter, hjb_tol=hjb_tol_eff) :
                ct_steady_state(m_ct; r_bounds=r_bounds, tol=Float64(tol), max_iter=max_iter, hjb_tol=hjb_tol_eff)
        ex = copy(ge.exogenous)
        ex[ge.unknowns[1]] = ge.unknowns[1] === :r ? ss_ct.r : ss_ct.K
        vals = try
            economy_steady_state(econ; exogenous=ex, params=all_p)
        catch
            return nothing
        end
        res = abs(get(vals, ge.targets[1], Inf))
        (abs(get(vals, :r, NaN) - ss_ct.r) < 1e-6 &&
         abs(get(vals, :w, NaN) - ss_ct.w) < 1e-6 &&
         res <= max(10.0 * Float64(tol), 1e-3)) || return nothing
        haskey(vals, :K) || (vals[:K] = ss_ct.K)
        haskey(vals, :L) || (vals[:L] = ss_ct.L)
        prices = Dict{Symbol,Float64}(k => v for (k, v) in vals if k in (:r, :w, :r_a, :r_b, :rk, :R, :p, :q, :i))
        return MultiBlockSteadyState{Float64,typeof(econ)}(
            vals, prices, Dict{Symbol,Any}(block_name(b) => ss_ct),
            all_p, res, ss_ct.converged, econ)
    end

    # Bridge 2b: 2-asset KMV `@time continuous` AgentBlock -> Broyden + nested-Brent `ct_two_asset_ge`
    if ir.clock === :continuous && n_cont == 2 &&
       length(ge.unknowns) == 2 && length(ge.targets) == 2 &&
       Set{Symbol}(ge.unknowns) == Set{Symbol}((:K, :r_b))
        B_sup = get(all_p, :B_supply, 1.0)
        low = _agent_try_lower_ct_2d(
            b, Dict{Symbol,Float64}(:r_a => 0.05, :r_b => 0.02, :w => 1.0, :tau => 0.02 * B_sup), all_p)
        low === nothing && return nothing
        m0 = low.model::CTTwoAsset{Float64}
        m_ct2 = CTTwoAsset{Float64}(
            m0.sigma, m0.rho, m0.r_a, m0.r_b, m0.chi, m0.w, m0.income,
            m0.b_max, m0.a_max, m0.Ib, m0.Ia, m0.cost,
            m0.chi0, m0.chi1, m0.chi2, m0.a_kink, m0.dmax,
            m0.a_power, m0.b_power, m0.tau,
            get(all_p, :alpha, m0.alpha), get(all_p, :delta, m0.delta),
            get(ge.exogenous, :Z, get(all_p, :Z, m0.Z)), B_sup,
        )
        tol_eff = Float64(tol)
        hjb_tol_eff = haskey(kwargs, :hjb_tol) ? Float64(kwargs[:hjb_tol]) : min(1e-6, tol_eff / 100.0)
        ct2_kw = Pair{Symbol,Any}[
            k => v for (k, v) in kwargs
            if k in (:K_init, :rb_init, :relax_K, :relax_rb, :hjb_max_iter, :Delta, :verbose)
        ]
        ge_ct2 = ct_two_asset_ge(m_ct2; tol=tol_eff, max_iter=max_iter,
                                 hjb_tol=hjb_tol_eff, ct2_kw...)
        sol2 = ge_ct2.solution
        C_agg2 = _ct2_aggregate_C(sol2)
        agent_outs = Dict{Symbol,Float64}()
        for (oname, _) in low.ck.agg_kernels
            ase_idx = findfirst(p -> p.first === oname, ir.aggregates)
            ase = ase_idx === nothing ? nothing : ir.aggregates[ase_idx].second
            if ase !== nothing && _symexpr_is_ident(ase, low.st_b.name)
                agent_outs[oname] = sol2.B
            elseif ase !== nothing && _symexpr_is_ident(ase, low.st_a.name)
                agent_outs[oname] = sol2.A
            elseif ase !== nothing && _symexpr_is_ident(ase, low.c_sym)
                agent_outs[oname] = C_agg2
            else
                return nothing
            end
        end
        ex = copy(ge.exogenous)
        ex[:K] = ge_ct2.K
        ex[:r_b] = ge_ct2.r_b
        exp_in = Dict{Symbol,Float64}(
            :r_a => ge_ct2.r_a, :r => ge_ct2.r_a, :w => ge_ct2.w, :tau => ge_ct2.tau)
        vals = _eval_dag_with_agent_outputs(econ, b, exp_in, agent_outs, ex, all_p)
        vals === nothing && return nothing
        g1 = get(vals, ge.targets[1], Inf)
        g2 = get(vals, ge.targets[2], Inf)
        dag_matches = isfinite(g1) && isfinite(g2) &&
            ((abs(g1 - ge_ct2.resid_illiquid) < 1e-6 && abs(g2 - ge_ct2.resid_liquid) < 1e-6) ||
             (abs(g2 - ge_ct2.resid_illiquid) < 1e-6 && abs(g1 - ge_ct2.resid_liquid) < 1e-6))
        dag_matches || return nothing
        res = max(abs(g1), abs(g2))
        haskey(vals, :L) || (vals[:L] = ge_ct2.L)
        prices = Dict{Symbol,Float64}(k => v for (k, v) in vals if k in (:r, :w, :r_a, :r_b, :rk, :R, :p, :q, :i))
        return MultiBlockSteadyState{Float64,typeof(econ)}(
            vals, prices, Dict{Symbol,Any}(block_name(b) => ge_ct2),
            all_p, res, ge_ct2.converged || ge_ct2.markets_cleared, econ)
    end

    # Bridge 3: Finite-age `@time discrete ages=1:J` AgentBlock -> `lifecycle_steady_state`
    if ir.clock === :discrete && ir.horizon === :finite && n_cont == 1 &&
       length(ge.unknowns) == 1 && length(ge.targets) == 1 && ge.unknowns[1] in (:K, :r)
        lc_low = _agent_try_lower_lifecycle_olg(
            b, Dict{Symbol,Float64}(:r => 0.03, :w => 1.0), all_p)
        lc_low === nothing && return nothing
        (lc_low.has_replacement || lc_low.rebatable_bequest ||
         (lc_low.tau_ss == 0.0 && lc_low.pen_ss == 0.0)) || return nothing
        m0 = lc_low.model::LifeCycleOLG{Float64}
        alpha_e = get(all_p, :alpha, m0.alpha)
        delta_e = get(all_p, :delta, m0.delta)
        Z_e = get(ge.exogenous, :Z, get(all_p, :Z, m0.Z))
        m_lc = LifeCycleOLG{Float64}(
            m0.J, m0.J_retire, m0.survival, m0.earnings, m0.income, m0.grid,
            m0.beta, m0.sigma, alpha_e, delta_e, Z_e,
            m0.n_pop, m0.replacement, m0.credit_limit, m0.annuities,
        )
        rb_lc = r_bounds === nothing ? (max(-delta_e + 1e-4, -0.02), 0.12) : r_bounds
        ss_lc = lifecycle_steady_state(m_lc; r_bounds=rb_lc, tol=Float64(tol), max_iter=max_iter)
        ex = copy(ge.exogenous)
        ex[ge.unknowns[1]] = ge.unknowns[1] === :r ? ss_lc.r : ss_lc.K
        vals = try
            economy_steady_state(econ; exogenous=ex, params=all_p)
        catch
            return nothing
        end
        g1 = get(vals, ge.targets[1], Inf)
        (isfinite(g1) &&
         abs(get(vals, :r, NaN) - ss_lc.r) < 1e-6 &&
         abs(get(vals, :w, NaN) - ss_lc.w) < 1e-6 &&
         abs(g1 - ss_lc.excess_demand) < 1e-4) || return nothing
        res = abs(g1)
        haskey(vals, :K) || (vals[:K] = ss_lc.K)
        haskey(vals, :L) || (vals[:L] = ss_lc.L)
        prices = Dict{Symbol,Float64}(k => v for (k, v) in vals if k in (:r, :w, :r_a, :r_b, :rk, :R, :p, :q, :i))
        return MultiBlockSteadyState{Float64,typeof(econ)}(
            vals, prices, Dict{Symbol,Any}(block_name(b) => ss_lc),
            all_p, res, ss_lc.converged, econ)
    end

    return nothing
end

function _preset_ge_steady_state(b::LifeCycleAgentBlock{T}, econ::Economy;
                                 tol::Real=1e-6, max_iter::Int=60,
                                 r_bounds=(-0.02, 0.12), kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    ss_lc = lifecycle_steady_state(b.model; tol=T(tol), max_iter=max_iter, r_bounds=r_bounds)
    C_lc = Float64(_lc_aggregate_X(ss_lc.c_policy, ss_lc.dist))
    aggs = Dict{Symbol,Float64}(
        :K => Float64(ss_lc.K), :A => Float64(ss_lc.K), :L => Float64(ss_lc.L),
        :Y => Float64(ss_lc.Y), :C => C_lc, :Z => Float64(b.model.Z),
        :r => Float64(ss_lc.r), :w => Float64(ss_lc.w), :asset_mkt => Float64(ss_lc.excess_demand))
    prices = Dict{Symbol,Float64}(:r => Float64(ss_lc.r), :w => Float64(ss_lc.w))
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(b.name => ss_lc), _econ_all_params(econ),
        abs(Float64(ss_lc.excess_demand)), ss_lc.converged, econ)
end

function _preset_ge_steady_state(b::DCEGMAgentBlock{T}, econ::Economy;
                                 tol::Real=1e-4, max_iter::Int=40, kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    eq = dcegm_steady_state(b.problem, b.firm; tol=T(tol), max_iter=max_iter)
    aggs = Dict{Symbol,Float64}(
        :K => Float64(eq.K), :A => Float64(eq.K), :L => Float64(eq.L),
        :Y => Float64(eq.Y), :Z => Float64(b.firm.Z),
        :r => Float64(eq.r), :w => Float64(eq.w), :asset_mkt => Float64(eq.excess_demand))
    prices = Dict{Symbol,Float64}(:r => Float64(eq.r), :w => Float64(eq.w))
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(b.name => eq), _econ_all_params(econ),
        abs(Float64(eq.excess_demand)), eq.converged, econ)
end

function _preset_ge_steady_state(b::LumpyFirmAgentBlock{T}, econ::Economy;
                                 tol::Real=1e-4, max_iter::Int=30, kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    ss_kt = khan_thomas_steady_state(b.firm; tol=T(tol), max_iter=max_iter)
    aggs = Dict{Symbol,Float64}(
        :K => Float64(ss_kt.K), :N => Float64(ss_kt.N), :Y => Float64(ss_kt.Y),
        :I => Float64(ss_kt.I), :C => Float64(ss_kt.C), :w => Float64(ss_kt.w),
        :Z => Float64(b.firm.Z), :wage_mkt => Float64(ss_kt.w - b.firm.phi * ss_kt.C))
    prices = Dict{Symbol,Float64}(:w => Float64(ss_kt.w), :p => Float64(ss_kt.p))
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(b.name => ss_kt), _econ_all_params(econ),
        abs(Float64(ss_kt.w - b.firm.phi * ss_kt.C)), ss_kt.converged, econ)
end

function _preset_ge_steady_state(b::IntermediaryAgentBlock{T}, econ::Economy;
                                 tol::Real=2e-3, max_iter::Int=20, kwargs...) where {T<:AbstractFloat}
    meta = _econ_meta_dict(econ)
    get(meta, :preset_fast_path, false) || return nothing
    ss_bk = intermediary_steady_state(b.system; tol=T(tol), max_iter=max_iter)
    aggs = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in ss_bk.aggregates)
    prices = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in ss_bk.prices)
    merge!(aggs, prices)
    aggs[:Z] = Float64(b.system.Z)
    aggs[:credit_mkt] = Float64(ss_bk.excess_demand)
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        aggs, prices, Dict{Symbol,Any}(b.name => ss_bk), _econ_all_params(econ),
        abs(Float64(ss_bk.excess_demand)), ss_bk.converged, econ)
end

# Fast-path MIT transition hooks for single-agent presets
function _preset_mit_transition(b::ContinuousTimeAgentBlock{T,CTAiyagari{T}}, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                dt::Real=0.25, kwargs...) where {T<:AbstractFloat}
    haskey(ss.block_states, b.name) && ss.block_states[b.name] isa CTSteadyState || return nothing
    ss_ct = ss.block_states[b.name]::CTSteadyState{T}
    z_path = T.(get(shocks, :Z, fill(Float64(b.model.Z), length(first(values(shocks))))))
    tr = ct_mit_shock(b.model, ss_ct, z_path; dt=dt)
    paths = Dict{Symbol,Vector{Float64}}(
        :K => Float64.(tr.K), :r => Float64.(tr.r), :w => Float64.(tr.w),
        :C => Float64.(tr.C), :Z => Float64.(tr.Z))
    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss, paths, shocks, length(z_path), 0.0, tr.converged, tr)
end

function _preset_mit_transition(b::ContinuousTimeAgentBlock{T,CTTwoAsset{T}}, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                dt::Real=0.25, kwargs...) where {T<:AbstractFloat}
    haskey(ss.block_states, b.name) && ss.block_states[b.name] isa CTTwoAssetGE || return nothing
    ge = ss.block_states[b.name]::CTTwoAssetGE{T}
    z_path = T.(get(shocks, :Z, fill(Float64(b.model.Z), length(first(values(shocks))))))
    tr = ct_two_asset_mit(b.model, ge, z_path; dt=dt)
    paths = Dict{Symbol,Vector{Float64}}(
        :K => Float64.(tr.K), :r_a => Float64.(tr.r_a), :r_b => Float64.(tr.r_b),
        :w => Float64.(tr.w), :B => Float64.(tr.B), :Z => Float64.(tr.Z))
    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss, paths, shocks, length(z_path), 0.0, tr.converged, tr)
end

function _preset_mit_transition(b::LifeCycleAgentBlock{T}, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                kwargs...) where {T<:AbstractFloat}
    haskey(ss.block_states, b.name) && ss.block_states[b.name] isa LifeCycleSteadyState || return nothing
    ss_lc = ss.block_states[b.name]::LifeCycleSteadyState{T}
    z_path = T.(get(shocks, :Z, fill(Float64(b.model.Z), length(first(values(shocks))))))
    tr = lifecycle_transition(b.model, z_path; ss=ss_lc, k0=ss_lc.K)
    paths = Dict{Symbol,Vector{Float64}}(
        :K => Float64.(tr.K), :r => Float64.(tr.r), :w => Float64.(tr.w),
        :Y => Float64.(tr.Y), :Z => Float64.(tr.Z))
    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss, paths, shocks, length(z_path), 0.0, tr.converged, tr)
end

function _preset_mit_transition(b::DCEGMAgentBlock{T}, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                kwargs...) where {T<:AbstractFloat}
    haskey(ss.block_states, b.name) && ss.block_states[b.name] isa DCEGMEquilibrium || return nothing
    eq = ss.block_states[b.name]::DCEGMEquilibrium{T}
    z_path = T.(get(shocks, :Z, fill(Float64(b.firm.Z), length(first(values(shocks))))))
    tr = dcegm_mit(eq, z_path)
    paths = Dict{Symbol,Vector{Float64}}(
        :K => Float64.(tr.K), :r => Float64.(tr.r), :w => Float64.(tr.w),
        :Y => Float64.(tr.Y), :Z => Float64.(tr.Z))
    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss, paths, shocks, length(z_path), 0.0, tr.converged, tr)
end

function _preset_mit_transition(b::LumpyFirmAgentBlock{T}, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                kwargs...) where {T<:AbstractFloat}
    haskey(ss.block_states, b.name) && ss.block_states[b.name] isa KhanThomasSteadyState || return nothing
    ss_kt = ss.block_states[b.name]::KhanThomasSteadyState{T}
    z_path = T.(get(shocks, :Z, fill(Float64(b.firm.Z), length(first(values(shocks))))))
    tr = khan_thomas_mit(ss_kt, z_path)
    paths = Dict{Symbol,Vector{Float64}}(
        :K => Float64.(tr.K), :N => Float64.(tr.N), :Y => Float64.(tr.Y),
        :I => Float64.(tr.I), :C => Float64.(tr.C), :Z => Float64.(tr.Z))
    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss, paths, shocks, length(z_path), 0.0, tr.converged, tr)
end

function _preset_mit_transition(b::IntermediaryAgentBlock{T}, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                kwargs...) where {T<:AbstractFloat}
    haskey(ss.block_states, b.name) && ss.block_states[b.name] isa IntermediarySteadyState || return nothing
    ss_bk = ss.block_states[b.name]::IntermediarySteadyState{T}
    z_path = T.(get(shocks, :Z, fill(Float64(b.system.Z), length(first(values(shocks))))))
    tr = intermediary_mit(ss_bk, z_path)
    paths = Dict{Symbol,Vector{Float64}}(
        :L => Float64.(tr.L), :Y => Float64.(tr.Y), :K => Float64.(tr.K),
        :rk => Float64.(tr.rk), :Z => Float64.(tr.Z))
    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss, paths, shocks, length(z_path), 0.0, tr.converged, tr)
end

function _preset_mit_transition(b::AgentBlock, econ::Economy,
                                ss::MultiBlockSteadyState, shocks::Dict{Symbol,Vector{Float64}};
                                dt::Real=0.25,
                                tol::Union{Nothing,Real}=nothing,
                                max_iter::Union{Nothing,Int}=nothing,
                                damping::Union{Nothing,Real}=nothing,
                                kwargs...)
    (length(shocks) == 1 && haskey(shocks, :Z) && haskey(ss.block_states, block_name(b))) || return nothing
    st = ss.block_states[block_name(b)]
    z_path = Float64.(shocks[:Z])
    Th = length(z_path)
    all_p = _econ_all_params(econ)
    ge = _econ_ge_defaults(econ)

    if st isa CTSteadyState{Float64}
        probe = _agent_solve_ct_hjb_ss(b, Dict{Symbol,Float64}(:r => st.r, :w => st.w), all_p;
                                       max_iter=3, tol=1e-2)
        probe.ct_model === nothing && return nothing
        m0 = probe.ct_model::CTAiyagari{Float64}
        m_ct = CTAiyagari{Float64}(
            get(all_p, :alpha, m0.alpha), m0.rho, m0.sigma, get(all_p, :delta, m0.delta),
            get(ge.exogenous, :Z, get(all_p, :Z, m0.Z)), m0.income, m0.a_min, m0.a_max, m0.I)
        tr = ct_mit_shock(m_ct, st, z_path;
                          dt=dt,
                          tol=Float64(something(tol, 1e-6)),
                          max_iter=something(max_iter, 300),
                          damping=Float64(something(damping, 0.3)))
        paths = Dict{Symbol,Vector{Float64}}(
            :K => copy(tr.K), :A => copy(tr.K), :r => copy(tr.r), :w => copy(tr.w),
            :C => copy(tr.C), :Z => copy(tr.Z),
            :Y => Float64[z_path[t] * tr.K[t]^m_ct.alpha * st.L^(1.0 - m_ct.alpha) for t in 1:Th],
            :asset_mkt => zeros(Float64, Th),
        )
        return EconomyTransition{Float64,typeof(econ)}(
            econ, ss, paths, shocks, Th, 0.0, tr.converged, tr)
    elseif st isa CTTwoAssetGE{Float64}
        B_sup = get(all_p, :B_supply, 1.0)
        low = _agent_try_lower_ct_2d(
            b, Dict{Symbol,Float64}(:r_a => st.r_a, :r_b => st.r_b, :w => st.w, :tau => st.tau), all_p)
        low === nothing && return nothing
        m0 = low.model::CTTwoAsset{Float64}
        m_ct2 = CTTwoAsset{Float64}(
            m0.sigma, m0.rho, m0.r_a, m0.r_b, m0.chi, m0.w, m0.income,
            m0.b_max, m0.a_max, m0.Ib, m0.Ia, m0.cost,
            m0.chi0, m0.chi1, m0.chi2, m0.a_kink, m0.dmax,
            m0.a_power, m0.b_power, m0.tau,
            get(all_p, :alpha, m0.alpha), get(all_p, :delta, m0.delta),
            get(ge.exogenous, :Z, get(all_p, :Z, m0.Z)), B_sup)
        ct2_mit_kw = Pair{Symbol,Any}[
            k => v for (k, v) in kwargs if k in (:relax_K, :relax_rb, :verbose)
        ]
        tr = ct_two_asset_mit(m_ct2, st, z_path;
                              dt=dt,
                              tol=Float64(something(tol, 1e-5)),
                              max_iter=something(max_iter, 200),
                              ct2_mit_kw...)
        paths = Dict{Symbol,Vector{Float64}}(
            :K => copy(tr.K), :A => copy(tr.K), :B => copy(tr.B), :C => copy(tr.C),
            :r_a => copy(tr.r_a), :r_b => copy(tr.r_b), :w => copy(tr.w),
            :tau => tr.r_b .* B_sup, :Z => copy(tr.Z),
            :Y => Float64[z_path[t] * (tr.K[t]^m_ct2.alpha) * (st.L^(1.0 - m_ct2.alpha)) for t in 1:Th],
            :asset_mkt => zeros(Float64, Th),
            :bond_mkt => tr.B .- B_sup,
        )
        return EconomyTransition{Float64,typeof(econ)}(
            econ, ss, paths, shocks, Th, 0.0, tr.converged, tr)
    elseif st isa LifeCycleSteadyState{Float64} && Th >= 3
        m_lc = st.spec
        tr = lifecycle_transition(m_lc, z_path;
                                  ss=st, k0=st.K,
                                  tol=Float64(something(tol, 1e-5)),
                                  max_iter=something(max_iter, 80),
                                  damping=Float64(something(damping, 0.5)))
        paths = Dict{Symbol,Vector{Float64}}(
            :K => copy(tr.K), :A => copy(tr.K), :r => copy(tr.r), :w => copy(tr.w),
            :Y => copy(tr.Y), :C => copy(tr.C), :Z => copy(tr.Z),
            :pension => copy(tr.pension), :transfer => copy(tr.transfer),
            :asset_mkt => zeros(Float64, Th),
        )
        return EconomyTransition{Float64,typeof(econ)}(
            econ, ss, paths, shocks, Th, 0.0, tr.converged, tr)
    end
    return nothing
end

# =============================================================================
# General Multi-Block Steady-State Solver (Works for ANY Custom AbstractBlock!)
# =============================================================================

function _collect_block_steady_states(
    econ::Economy,
    vals::Dict{Symbol,Float64},
    all_p::Dict{Symbol,Float64},
    ge_unknowns::Vector{Symbol}=Symbol[],
)
    b_states = Dict{Symbol,Any}()
    is_huggett = (ge_unknowns == Symbol[:r]) && !haskey(vals, :K)
    for blk_raw in econ.blocks
        b = _econ_unwrap_block(blk_raw)
        b isa AbstractAgentBlock || continue
        ports = block_ports(b)
        inp_vals = Dict{Symbol,Float64}(inp => vals[inp] for inp in ports.inputs if haskey(vals, inp))
        if b isa AgentBlock
            fss = _agent_full_steady_state(b, inp_vals, all_p)
            if hasproperty(fss, :ha_ss) && fss.ha_ss !== nothing
                ha_ss = fss.ha_ss::HASteadyState{Float64}
                haskey(vals, :K) && (ha_ss.aggregates[:K] = vals[:K])
                haskey(vals, :Y) && (ha_ss.aggregates[:Y] = vals[:Y])
                haskey(vals, :L) && (ha_ss.aggregates[:L] = vals[:L])
                is_huggett && (ha_ss.aggregates[:K_demand] = 0.0)
                b_states[block_name(b)] = ha_ss
            elseif hasproperty(fss, :ct_ss) && fss.ct_ss !== nothing
                b_states[block_name(b)] = fss.ct_ss
            elseif hasproperty(fss, :ct2_sol) && fss.ct2_sol !== nothing
                sol2 = fss.ct2_sol::CTTwoAssetSolution{Float64}
                if haskey(vals, :K) && haskey(vals, :r_b)
                    B_sup = get(all_p, :B_supply, get(vals, :B, sol2.B))
                    res_a = sol2.A - vals[:K]
                    res_b = sol2.B - B_sup
                    L_v = haskey(vals, :L) ? vals[:L] :
                          (hasproperty(fss, :ct2_model) && fss.ct2_model !== nothing ?
                           _ct2_labor(fss.ct2_model::CTTwoAsset{Float64}) : 1.0)
                    Y_v = get(vals, :Y, vals[:K]^get(all_p, :alpha, 0.36) * L_v^(1.0 - get(all_p, :alpha, 0.36)))
                    clr = max(abs(res_a), abs(res_b)) < 1e-3
                    b_states[block_name(b)] = CTTwoAssetGE{Float64}(
                        get(vals, :r_a, 0.0), vals[:r_b], get(vals, :w, 1.0),
                        get(vals, :tau, vals[:r_b] * B_sup), vals[:K], sol2.B, L_v, Y_v,
                        sol2, res_a, res_b, clr, clr && sol2.hjb_converged, 0,
                    )
                else
                    b_states[block_name(b)] = sol2
                end
            elseif hasproperty(fss, :lc_ss) && fss.lc_ss !== nothing
                b_states[block_name(b)] = fss.lc_ss
            else
                b_states[block_name(b)] = fss
            end
        elseif b isa DiscreteHAAgentBlock
            _, s = _discrete_ha_pe(b, inp_vals)
            haskey(vals, :K) && (s.aggregates[:K] = vals[:K])
            haskey(vals, :Y) && (s.aggregates[:Y] = vals[:Y])
            is_huggett && (s.aggregates[:K_demand] = 0.0)
            b_states[b.name] = s
        elseif b isa EndogenousMarkovHAAgentBlock
            _, s, _ = _endo_markov_ha_pe(b, inp_vals)
            haskey(vals, :K) && (s.aggregates[:K] = vals[:K])
            b_states[b.name] = s
        end
    end
    return b_states
end

function _multi_block_steady_state(
    econ::Economy;
    unknowns=nothing,
    targets=nothing,
    exogenous=nothing,
    initial_guess=nothing,
    bounds=nothing,
    params::AbstractDict=Dict{Symbol,Float64}(),
    solver=nothing,
    tol::Real=1e-6,
    max_iter::Int=60,
    kwargs...,
)
    # Fast-path dispatch for single-agent preset / verified-DAG economies when no custom unknowns/targets/bounds override
    if bounds === nothing && unknowns === nothing && targets === nothing && isempty(params)
        agent_blks = [_econ_unwrap_block(b) for b in econ.blocks if b isa AbstractAgentBlock]
        if length(agent_blks) == 1
            fast = _preset_ge_steady_state(agent_blks[1], econ;
                                           tol=tol, max_iter=max_iter, kwargs...)
            fast !== nothing && return fast
        end
    end

    ge = _econ_ge_defaults(econ; unknowns=unknowns, targets=targets,
                           exogenous=exogenous, initial_guess=initial_guess)
    all_p = _econ_all_params(econ, params)

    # Pure feed-forward DAG evaluation (no unknowns/targets to clear)
    if isempty(ge.unknowns)
        vals = economy_steady_state(econ; exogenous=ge.exogenous, params=all_p)
        prices = Dict{Symbol,Float64}(k => v for (k, v) in vals if k in (:r, :w, :r_a, :r_b, :rk, :R, :p, :q, :i))
        b_states = _collect_block_steady_states(econ, vals, all_p, ge.unknowns)
        return MultiBlockSteadyState{Float64,typeof(econ)}(
            vals, prices, b_states, all_p, 0.0, true, econ)
    end

    length(ge.unknowns) == length(ge.targets) || throw(DimensionMismatch(
        "steady_state: number of unknowns ($(length(ge.unknowns))) must equal number of targets ($(length(ge.targets)))."))

    U = ge.unknowns
    G = ge.targets
    nU = length(U)

    eval_dag = function (x::AbstractVector{Float64})
        ex = copy(ge.exogenous)
        for i in 1:nU
            ex[U[i]] = x[i]
        end
        return economy_steady_state(econ; exogenous=ex, params=all_p)
    end

    res_fn = function (x::AbstractVector{Float64})
        vals = eval_dag(x)
        return Float64[vals[g] for g in G]
    end

    x_sol = zeros(Float64, nU)
    conv = false
    res_norm = Inf
    explicit_bounds = bounds !== nothing
    warm_cache = Dict{Symbol,Matrix{Float64}}()
    inner_tol = clamp(Float64(tol) * 1e-2, 1e-13, 1e-10)
    _with_egm_warm(@nospecialize(fn)) =
        Base.ScopedValues.with(_UnspecializedLogThunk(fn),
                               _EGM_WARM_CACHE => warm_cache,
                               _EGM_INNER_TOL => inner_tol)

    _with_egm_warm() do
        if nU == 1
            # 1D Brent-Dekker over explicit or domain-aware default bracket
            bnds = bounds !== nothing ? bounds : ge.bounds
            lo, hi = if bnds !== nothing
                Float64(bnds[1]), Float64(bnds[2])
            elseif ge.guess !== nothing
                g0 = ge.guess[1]
                span = max(abs(g0) * 0.5, 0.5)
                (g0 > 0.0 ? max(1e-4, g0 - span) : g0 - span), g0 + span
            elseif U[1] === :r
                beta_g = clamp(get(all_p, :beta, 0.96), 0.5, 0.9999)
                (-0.04, 1.0 / beta_g - 1.0 - 1e-4)
            else
                (0.25, 40.0)
            end
            lo < hi || throw(ArgumentError(
                "steady_state: lower bound ($lo) must be strictly less than upper bound ($hi)."))
            f1(u::Float64) = res_fn(Float64[u])[1]
            flo = f1(lo)
            fhi = f1(hi)
            tol_f = Float64(tol)

            if explicit_bounds
                # Strict explicit user `bounds` (#1133): never expand outside [lo, hi]
                # and never fall back to unconstrained Dogleg outside [lo, hi].
                # If endpoints have the same sign, scan interior points inside (lo, hi)
                # for a sign-change sub-bracket.
                best_u = abs(flo) <= abs(fhi) ? lo : hi
                best_f = abs(flo) <= abs(fhi) ? flo : fhi
                if flo * fhi > 0.0
                    n_scan = 16
                    prev_u, prev_f = lo, flo
                    for k_s in 1:(n_scan - 1)
                        uk = lo > 0.0 && hi / lo > 4.0 ?
                             exp(log(lo) + (k_s / n_scan) * (log(hi) - log(lo))) :
                             lo + (k_s / n_scan) * (hi - lo)
                        fk = f1(uk)
                        if abs(fk) < abs(best_f)
                            best_u, best_f = uk, fk
                        end
                        if prev_f * fk <= 0.0
                            lo, flo = prev_u, prev_f
                            hi, fhi = uk, fk
                            break
                        end
                        prev_u, prev_f = uk, fk
                    end
                    if flo * fhi > 0.0 && prev_f * fhi <= 0.0
                        lo, flo = prev_u, prev_f
                    end
                end
                if flo * fhi <= 0.0
                    r_star, f_star, _ = _brent_root(f1, lo, hi, flo, fhi;
                                                    tol=min(1e-12, tol_f * 1e-3),
                                                    ftol=tol_f,
                                                    max_eval=max(max_iter, 40))
                    x_sol[1] = r_star
                    res_norm = abs(f_star)
                    conv = res_norm <= max(tol_f, 10.0 * tol_f)
                else
                    x_sol[1] = best_u
                    res_norm = abs(best_f)
                    conv = res_norm <= tol_f
                end
            else
                # Gentle bracket expansion if same sign (auto-guessed bracket only)
                for _ in 1:6
                    (flo * fhi <= 0.0) && break
                    span = hi - lo
                    lo_try = U[1] === :r ? (lo - 0.5 * span) : (lo > 0.0 ? max(1e-4, lo * 0.5) : lo - span)
                    hi_try = U[1] === :r ? min(hi + 0.5 * span, 0.25) : (hi > 0.0 ? hi * 2.0 : hi + span)
                    flo_try = f1(lo_try)
                    fhi_try = f1(hi_try)
                    if flo_try * flo <= 0.0
                        hi, fhi = lo, flo
                        lo, flo = lo_try, flo_try
                        break
                    elseif fhi * fhi_try <= 0.0
                        lo, flo = hi, fhi
                        hi, fhi = hi_try, fhi_try
                        break
                    end
                    lo, flo = lo_try, flo_try
                    hi, fhi = hi_try, fhi_try
                end
                if flo * fhi <= 0.0
                    r_star, f_star, _ = _brent_root(f1, lo, hi, flo, fhi;
                                                    tol=min(1e-12, tol_f * 1e-3),
                                                    ftol=tol_f,
                                                    max_eval=max(max_iter, 40))
                    x_sol[1] = r_star
                    res_norm = abs(f_star)
                    conv = res_norm <= max(tol_f, 10.0 * tol_f)
                else
                    # Fallback to Dogleg trust-region from best endpoint or guess
                    x0 = ge.guess !== nothing ? copy(ge.guess) : Float64[abs(flo) < abs(fhi) ? lo : hi]
                    f_tr! = (F, x) -> (F .= res_fn(Float64.(x)))
                    res_tr = _solve_nonlinear_dogleg(f_tr!, x0; abstol=Float64(tol), maxiters=max_iter)
                    x_sol .= res_tr.u
                    res_norm = norm(res_fn(x_sol), Inf)
                    conv = res_tr.converged || res_norm < 10.0 * tol
                end
            end
        else
            x0 = ge.guess !== nothing ? copy(ge.guess) : ones(Float64, nU)
            if explicit_bounds && bounds isa AbstractVector && length(bounds) == nU
                b_lo = Float64[bounds[i][1] for i in 1:nU]
                b_hi = Float64[bounds[i][2] for i in 1:nU]
                for i in 1:nU
                    x0[i] = clamp(x0[i], b_lo[i], b_hi[i])
                end
                f_tr! = function (F, x)
                    xc = clamp.(Float64.(x), b_lo, b_hi)
                    r = res_fn(xc)
                    @inbounds for i in 1:nU
                        pen = x[i] < b_lo[i] ? (x[i] - b_lo[i]) :
                              (x[i] > b_hi[i] ? (x[i] - b_hi[i]) : 0.0)
                        F[i] = r[i] + 1e3 * pen
                    end
                    return F
                end
                res_tr = _solve_nonlinear_dogleg(f_tr!, x0; abstol=Float64(tol), maxiters=max_iter)
                x_sol .= res_tr.u
                in_box = all(i -> b_lo[i] - 1e-10 <= x_sol[i] <= b_hi[i] + 1e-10, 1:nU)
                in_box && (x_sol .= clamp.(x_sol, b_lo, b_hi))
                res_norm = norm(res_fn(in_box ? x_sol : clamp.(x_sol, b_lo, b_hi)), Inf)
                conv = in_box && (res_tr.converged || res_norm < 10.0 * tol)
            else
                f_tr! = (F, x) -> (F .= res_fn(Float64.(x)))
                res_tr = _solve_nonlinear_dogleg(f_tr!, x0; abstol=Float64(tol), maxiters=max_iter)
                x_sol .= res_tr.u
                res_norm = norm(res_fn(x_sol), Inf)
                conv = res_tr.converged || res_norm < 10.0 * tol
            end
        end
    end

    vals = _with_egm_warm(() -> eval_dag(x_sol))
    prices = Dict{Symbol,Float64}(k => v for (k, v) in vals if k in (:r, :w, :r_a, :r_b, :rk, :R, :p, :q, :i))
    b_states = _with_egm_warm(() -> _collect_block_steady_states(econ, vals, all_p, ge.unknowns))
    # Propagate inner agent block convergence (e.g. failed EGM or violated β·R < 1; #1133)
    for bs in values(b_states)
        if (bs isa HASteadyState || bs isa CTSteadyState) && !bs.converged
            conv = false
        end
    end
    return MultiBlockSteadyState{Float64,typeof(econ)}(
        vals, prices, b_states, all_p, res_norm, conv, econ)
end

# =============================================================================
# Strict Capability-Checked solve(::Economy, ::AbstractSolver)
# =============================================================================

function _require_ssj_capable(econ::Economy)
    for b in econ.blocks
        ok = has_capability(b, HasFakeNewsSSJ) || has_capability(b, HasMitSSJ) ||
             has_capability(b, HasFlatResiduals)
        if !ok
            throw(SpecificationError(
                "solve(econ, SSJ()): block `:$(block_name(b))` ($(typeof(b))) lacks `HasFakeNewsSSJ`/`HasMitSSJ` capability (MIT-only, e.g. discrete-choice kinks). Use `steady_state(econ)` or `transition(econ, shock_path)` instead.";
                context="solve"))
        end
    end
    return nothing
end

function solve(econ::Economy, solver::Perturbation; ss=nothing, kwargs...)
    if _economy_has_agents(econ) || !all(b -> has_capability(b, HasPerturbation) || has_capability(b, HasFlatResiduals), econ.blocks)
        throw(SpecificationError(
            "solve(econ, Perturbation()): economy `:$(econ.name)` contains blocks without `HasPerturbation` capability. Use `SSJ()`, `Reiter()`, or `transition(econ, shock_path)`.";
            context="solve"))
    end
    if solver.order > 1
        return solve(econ; method=:perturbation, order=solver.order, ss=ss, kwargs...)
    end
    return solve(econ; method=solver.method, order=1, ss=ss, kwargs...)
end

function solve(econ::Economy, solver::Projection; ss=nothing, kwargs...)
    _economy_has_agents(econ) && throw(SpecificationError(
        "solve(econ, Projection()): global Chebyshev projection requires a flat RA economy.";
        context="solve"))
    return solve(econ; method=:projection, ss=ss, degree=solver.degree,
                 max_iter=solver.max_iter, tol=solver.tol, kwargs...)
end

function solve(econ::Economy, solver::PFI; ss=nothing, kwargs...)
    _economy_has_agents(econ) && throw(SpecificationError(
        "solve(econ, PFI()): global PFI requires a flat RA economy.";
        context="solve"))
    return solve(econ; method=:pfi, ss=ss, degree=solver.degree,
                 damping=solver.damping, max_iter=solver.max_iter, tol=solver.tol, kwargs...)
end

function solve(econ::Economy, solver::VFI; ss=nothing, kwargs...)
    _economy_has_agents(econ) && throw(SpecificationError(
        "solve(econ, VFI()): global Bellman VFI requires a flat RA economy.";
        context="solve"))
    return vfi_solver(econ; ss=ss, max_iter=solver.max_iter, tol=solver.tol,
                      howard_steps=solver.howard_steps, kwargs...)
end

function solve(econ::Economy, solver::RationalInattention; ss=nothing, kwargs...)
    if _has_ge_ri_spec(econ)
        return solve_ge_ri(econ, solver; ss=ss)
    end
    _has_ri_spec(econ) || throw(SpecificationError(
        "solve(econ, RationalInattention()): economy `:$(econ.name)` has no `@information Shannon(...)` specification.";
        context="solve"))
    return solve(econ; method=:ri, ss=ss,
                 strategic_complementarity=solver.strategic_complementarity,
                 horizon=solver.horizon, kwargs...)
end

# Strip pre-GE information decoration to compute the base FIRE block Jacobian ONCE
function _block_fire_jacobian(blk::AbstractBlock, T_horizon::Int;
                              inputs, params, ss, eps)
    if blk isa _AnyInfoBlock
        return _block_fire_jacobian(blk.block, T_horizon;
                                    inputs=inputs, params=params, ss=ss, eps=eps)
    elseif blk isa DiscreteHAAgentBlock{T} where {T}
        b_fi = DiscreteHAAgentBlock{eltype(blk.dx),FullInformation}(
            blk.name, blk.inputs, blk.outputs, blk.individual, blk.grid, blk.income,
            blk.params, blk.model, blk.distribution, FullInformation(), blk.dx)
        return block_jacobian(b_fi, T_horizon; inputs=inputs, params=params, ss=ss, eps=eps)
    elseif blk isa AgentBlock
        return _agent_fire_jacobian(blk, T_horizon;
                                    inputs=inputs, params=params, ss=ss, eps=eps)
    elseif blk isa EquationBlock && !isempty(blk.ir.information)
        b_fi = EquationBlock(BlockIR(
            blk.ir.name; inputs=blk.ir.inputs, outputs=blk.ir.outputs,
            parameters=blk.ir.parameters, variables=blk.ir.variables,
            shocks=blk.ir.shocks, information=InformationDecl[],
            equations=blk.ir.equations, constraints=blk.ir.constraints,
            steady_state_exprs=blk.ir.steady_state_exprs,
            calibrations=blk.ir.calibrations, optimize=blk.ir.optimize), blk.kernel_cache)
        return block_jacobian(b_fi, T_horizon; inputs=inputs, params=params, ss=ss, eps=eps)
    end
    return block_jacobian(blk, T_horizon; inputs=inputs, params=params, ss=ss, eps=eps)
end

# Propagate precomputed per-block Jacobians through the DAG and solve H_U * dU = -H_Z * dZ
function _assemble_ssj_from_block_jacs(
    econ::Economy,
    order::Vector{Int},
    blk_jacs::Vector{Dict{Tuple{Symbol,Symbol},Matrix{Float64}}},
    T_horizon::Int,
    unknowns::Vector{Symbol},
    targets::Vector{Symbol},
    shocks::Vector{Symbol},
)
    roots = Symbol[unknowns...; shocks...]
    total_J = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    IT = Matrix{Float64}(I, T_horizon, T_horizon)
    for r in roots
        total_J[(r, r)] = IT
    end
    for idx in order
        blk = econ.blocks[idx]
        ports = block_ports(blk)
        J_blk = blk_jacs[idx]
        for out in ports.outputs
            for r in roots
                acc = zeros(Float64, T_horizon, T_horizon)
                any_nz = false
                for inp in ports.inputs
                    J_inp_r = get(total_J, (inp, r), nothing)
                    J_inp_r === nothing && continue
                    J_out_inp = get(J_blk, (out, inp), nothing)
                    J_out_inp === nothing && continue
                    mul!(acc, J_out_inp, J_inp_r, 1.0, 1.0)
                    any_nz = true
                end
                if any_nz
                    total_J[(out, r)] = acc
                end
            end
        end
    end
    nU = length(unknowns)
    nZ = length(shocks)
    H_U = zeros(Float64, nU * T_horizon, nU * T_horizon)
    H_Z = zeros(Float64, nU * T_horizon, nZ * T_horizon)
    for (ti, tgt) in enumerate(targets)
        r_slice = ((ti - 1) * T_horizon + 1):(ti * T_horizon)
        for (ui, unk) in enumerate(unknowns)
            c_slice = ((ui - 1) * T_horizon + 1):(ui * T_horizon)
            Jmat = get(total_J, (tgt, unk), nothing)
            Jmat === nothing || (H_U[r_slice, c_slice] .= Jmat)
        end
        for (zi, shk) in enumerate(shocks)
            c_slice = ((zi - 1) * T_horizon + 1):(zi * T_horizon)
            Jmat = get(total_J, (tgt, shk), nothing)
            Jmat === nothing || (H_Z[r_slice, c_slice] .= Jmat)
        end
    end
    G_U = -(H_U \ H_Z)
    return (H_U=H_U, H_Z=H_Z, G_U=G_U, total_J=total_J)
end

function _ssj_block_ss_arg(blk::AbstractBlock, ss_use::Union{Nothing,MultiBlockSteadyState},
                           ss_vals::Dict{Symbol,Float64})
    ss_use === nothing && return ss_vals
    b_inner = _econ_unwrap_block(blk)
    bname = block_name(b_inner)
    haskey(ss_use.block_states, bname) || return ss_vals
    st = ss_use.block_states[bname]
    if b_inner isa AgentBlock ||
       (b_inner isa DiscreteHAAgentBlock && st isa HASteadyState) ||
       (b_inner isa ContinuousTimeAgentBlock && st isa CTTwoAssetGE)
        return st
    end
    return ss_vals
end

function _ssj_ss_vals_from_ss(econ::Economy, ss_use::Union{Nothing,MultiBlockSteadyState},
                              exogenous::AbstractDict, all_p::AbstractDict)
    if ss_use !== nothing
        ss_vals = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in exogenous)
        for (k, v) in ss_use.aggregates
            ss_vals[Symbol(k)] = Float64(v)
        end
        all_ports_present = all(econ.blocks) do blk
            ports = block_ports(blk)
            all(p -> haskey(ss_vals, p), ports.inputs) && all(p -> haskey(ss_vals, p), ports.outputs)
        end
        all_ports_present && return ss_vals
    end
    return economy_steady_state(econ; exogenous=exogenous, params=all_p)
end

function _ssj_jacobian_from_ss(
    econ::Economy,
    ss_use::Union{Nothing,MultiBlockSteadyState},
    T_horizon::Int,
    unknowns::AbstractVector{Symbol},
    targets::AbstractVector{Symbol},
    shocks::AbstractVector{Symbol},
    exogenous::AbstractDict,
    all_p::AbstractDict,
    eps::Real,
)
    order = validate_block_dag(econ.blocks)
    ss_vals = _ssj_ss_vals_from_ss(econ, ss_use, exogenous, all_p)
    n_blk = length(econ.blocks)
    block_jacs = Vector{Dict{Tuple{Symbol,Symbol},Matrix{Float64}}}(undef, n_blk)
    for idx in 1:n_blk
        blk = econ.blocks[idx]
        blk_ss = _ssj_block_ss_arg(blk, ss_use, ss_vals)
        block_jacs[idx] = block_jacobian(blk, T_horizon;
                                         inputs=ss_vals, params=all_p, ss=blk_ss, eps=eps)
    end
    res = _assemble_ssj_from_block_jacs(
        econ, order, block_jacs, T_horizon,
        Symbol[unknowns...], Symbol[targets...], Symbol[shocks...])
    return (H_U=res.H_U, H_Z=res.H_Z, G_U=res.G_U, steady_state=ss_vals, total_J=res.total_J)
end

# Endogenous-gain HANK-RI outer GE fixed point (Auclert, Rognlie & Straub 2020; Pfäuti 2024):
# Computes unattenuated FIRE block Jacobians ONCE, then iterates each Shannon block's
# optimal `solve_ri_kalman` signal structure against the endogenous GE input impulse paths.
function _endogenous_gain_ssj_jacobian(
    econ::Economy,
    T_horizon::Int,
    unknowns::Vector{Symbol},
    targets::Vector{Symbol},
    shocks::Vector{Symbol},
    exogenous::AbstractDict,
    all_p::AbstractDict,
    eps::Float64,
    rho_def::Float64,
    sig_def::Float64,
    ri_tol::Float64,
    ri_max_iter::Int,
    ss_use::Union{Nothing,MultiBlockSteadyState}=nothing,
)
    order = validate_block_dag(econ.blocks)
    ss_vals = _ssj_ss_vals_from_ss(econ, ss_use, exogenous, all_p)
    n_blk = length(econ.blocks)
    shannon_blks = Int[]
    shannon_infos = Dict{Int,Shannon}()
    for idx in 1:n_blk
        info = block_information(econ.blocks[idx], all_p)
        if info isa Shannon
            push!(shannon_blks, idx)
            shannon_infos[idx] = info
        end
    end

    # Compute unattenuated FIRE block Jacobians ONCE for Shannon blocks; normal for others
    fire_jacs = Vector{Dict{Tuple{Symbol,Symbol},Matrix{Float64}}}(undef, n_blk)
    cur_jacs = Vector{Dict{Tuple{Symbol,Symbol},Matrix{Float64}}}(undef, n_blk)
    for idx in 1:n_blk
        blk = econ.blocks[idx]
        blk_ss = _ssj_block_ss_arg(blk, ss_use, ss_vals)
        if haskey(shannon_infos, idx)
            J_fi = _block_fire_jacobian(blk, T_horizon;
                                        inputs=ss_vals, params=all_p, ss=blk_ss, eps=eps)
            fire_jacs[idx] = J_fi
            info = shannon_infos[idx]
            cur_jacs[idx] = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
                k => Matrix{Float64}(apply_information(M, info)) for (k, M) in J_fi
            )
        else
            J_b = block_jacobian(blk, T_horizon;
                                 inputs=ss_vals, params=all_p, ss=blk_ss, eps=eps)
            fire_jacs[idx] = J_b
            cur_jacs[idx] = J_b
        end
    end

    # Build unit AR(1) aggregate shock stacks (nZ columns of length nZ * T_horizon)
    nZ = length(shocks)
    nU = length(unknowns)
    dZ_mat = zeros(Float64, nZ * T_horizon, nZ)
    for iz in 1:nZ, t in 1:T_horizon
        dZ_mat[(iz - 1) * T_horizon + t, iz] = sig_def * (rho_def^(t - 1))
    end

    # Fast path if every Shannon block is at a boundary (full info or zero info)
    all_boundary = all(idx -> begin
        sh = shannon_infos[idx]
        (sh.capacity !== nothing && (isinf(sh.capacity) || sh.capacity == 0.0)) ||
        (sh.cost !== nothing && (sh.cost == 0.0 || isinf(sh.cost)))
    end, shannon_blks)

    res = _assemble_ssj_from_block_jacs(econ, order, cur_jacs, T_horizon, unknowns, targets, shocks)
    if all_boundary
        return (H_U=res.H_U, H_Z=res.H_Z, G_U=res.G_U, steady_state=ss_vals, total_J=res.total_J)
    end

    dU_prev = res.G_U * dZ_mat
    X_hist = Vector{Vector{Float64}}()
    F_hist = Vector{Vector{Float64}}()
    x_cur = vec(copy(dU_prev))

    for _ in 1:ri_max_iter
        # Update each Shannon block's endogenous RI Kalman operator against current GE input paths
        for idx in shannon_blks
            sh = shannon_infos[idx]
            if (sh.capacity !== nothing && (isinf(sh.capacity) || sh.capacity == 0.0)) ||
               (sh.cost !== nothing && (sh.cost == 0.0 || isinf(sh.cost)))
                continue
            end
            blk = econ.blocks[idx]
            ports = block_ports(blk)
            inps = ports.inputs
            n_in = length(inps)
            n_in == 0 && continue
            J_fi = fire_jacs[idx]

            # Build n_in × nZ × T_horizon perceived aggregate input impulse tensor
            irf_in = [zeros(Float64, n_in, nZ) for _ in 1:T_horizon]
            M_diag = zeros(Float64, n_in)
            for (ii, inp) in enumerate(inps)
                # Payoff weight proportional to squared sequence-space Jacobian norm on input `inp`
                w_sq = 0.0
                for out in ports.outputs
                    M_oi = get(J_fi, (out, inp), nothing)
                    M_oi === nothing || (w_sq += sum(abs2, M_oi) / T_horizon)
                end
                M_diag[ii] = max(w_sq, 1e-8)

                for iz in 1:nZ
                    # Equilibrium path of `inp` following shock `iz`
                    vec_in = zeros(Float64, T_horizon)
                    u_pos = findfirst(==(inp), unknowns)
                    if u_pos !== nothing
                        vec_in .= @view dU_prev[((u_pos - 1) * T_horizon + 1):(u_pos * T_horizon), iz]
                    elseif inp == shocks[iz]
                        vec_in .= @view dZ_mat[((iz - 1) * T_horizon + 1):(iz * T_horizon), iz]
                    else
                        for (iu, u) in enumerate(unknowns)
                            J_iu = get(res.total_J, (inp, u), nothing)
                            J_iu === nothing || mul!(vec_in, J_iu,
                                @view(dU_prev[((iu - 1) * T_horizon + 1):(iu * T_horizon), iz]), 1.0, 1.0)
                        end
                        J_iz = get(res.total_J, (inp, shocks[iz]), nothing)
                        J_iz === nothing || mul!(vec_in, J_iz,
                            @view(dZ_mat[((iz - 1) * T_horizon + 1):(iz * T_horizon), iz]), 1.0, 1.0)
                    end
                    for t in 1:T_horizon
                        irf_in[t][ii, iz] = vec_in[t]
                    end
                end
            end

            rl = _ge_ri_realize_ma(irf_in; max_rank=min(6, max(2, div(T_horizon, 3))))
            if rl.zero_target
                continue
            end
            beta_blk = Float64(get(all_p, :beta, get(all_p, :beta_hh, 0.96)))
            beta_blk = clamp(beta_blk, 0.5, 0.999)
            prob_ri = RationalInattentionProblem(
                rl.A, rl.B, rl.H;
                M=Matrix{Float64}(Diagonal(M_diag)),
                beta=beta_blk,
                channel=sh,
            )
            sk = solve_ri_kalman(prob_ri)
            cur_jacs[idx] = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
                k => Matrix{Float64}(apply_information(M, sk)) for (k, M) in J_fi
            )
        end

        res_new = _assemble_ssj_from_block_jacs(econ, order, cur_jacs, T_horizon, unknowns, targets, shocks)
        dU_new = res_new.G_U * dZ_mat
        g_cur = vec(dU_new)
        diff = maximum(abs, g_cur .- x_cur; init=0.0)
        res = res_new
        if diff < ri_tol
            break
        end
        x_next = _ge_anderson_step!(X_hist, F_hist, x_cur, g_cur, 4, 0.75)
        x_cur = x_next
        dU_prev = reshape(copy(x_cur), nU * T_horizon, nZ)
    end

    return (H_U=res.H_U, H_Z=res.H_Z, G_U=res.G_U, steady_state=ss_vals, total_J=res.total_J)
end

"""
    solve(econ::Economy, solver::SSJ;
          ss=nothing, unknowns=nothing, targets=nothing, shocks=nothing,
          exogenous=nothing, params=Dict{Symbol,Float64}(), observables=nothing,
          rho=nothing, sigma=nothing, kwargs...) -> SSJEconomySolution

Solve a multi-block or heterogeneous-agent [`Economy`](@ref) to first order in
sequence space using [`SSJ`](@ref) and build a reduced Ho-Kalman state-space
realization.

Typed solver overloads `solve(econ::Economy, solver::AbstractSolver; ss=nothing, kwargs...)`
also dispatch [`Perturbation`](@ref), [`Projection`](@ref), [`PFI`](@ref),
[`VFI`](@ref), [`RationalInattention`](@ref), [`Reiter`](@ref), and
[`KrusellSmith`](@ref), forwarding solver options such as `tol` and `max_iter`
through `kwargs...`.

# Arguments
- `econ::Economy`: assembled single-block or multi-block macroeconomic model.
- `solver::SSJ`: sequence-space Jacobian solver configuration (or another [`AbstractSolver`](@ref) subtype).

# Keyword Arguments
- `ss::Union{Nothing,MultiBlockSteadyState}=nothing`: optional precomputed steady state; solved automatically when `nothing`.
- `unknowns=nothing`: override for general-equilibrium unknown port symbols (falls back to `solver.unknowns` or economy metadata).
- `targets=nothing`: override for market-clearing target port symbols (falls back to `solver.targets` or economy metadata).
- `shocks=nothing`: override for aggregate shock input symbols (falls back to `solver.shocks` or economy metadata).
- `exogenous=nothing`: optional dictionary of steady-state exogenous input values.
- `params::AbstractDict=Dict{Symbol,Float64}()`: parameter overrides merged onto the economy defaults.
- `observables::Union{Nothing,AbstractVector{Symbol}}=nothing`: ordered subset of DAG variables included in the Ho-Kalman observation equations (`nothing` selects all non-target, non-shock variables).
- `rho::Union{Nothing,Real}=nothing`: AR(1) persistence of unit impulse paths used to construct the realization (`nothing` infers from economy metadata/parameters or `0.9`).
- `sigma::Union{Nothing,Real}=nothing`: impact standard deviation of shock impulses (`nothing` infers from economy metadata/parameters or `1.0`).
- `tol::Real=1e-8`: convergence tolerance forwarded via `kwargs...` to iterative steady-state or [`MultiBlockRIProblem`](@ref) solvers.
- `max_iter::Int=200`: iteration limit forwarded via `kwargs...` to iterative steady-state or [`MultiBlockRIProblem`](@ref) solvers.
- `capital_timing::Symbol=:auto`: capital reporting convention for [`Reiter`](@ref) solutions (`:auto` matches the economy's end-of-period vs. predetermined `K` convention, or force `:end_of_period` / `:predetermined`).

# Returns
- `SSJEconomySolution{Float64}`: sequence-space Jacobians, exact IRF paths, and Ho-Kalman reduced state-space realization.

# Throws
- `SpecificationError`: if any block lacks SSJ capability or required `unknowns`, `targets`, or `shocks` are undeclared.

# See Also
[`SSJ`](@ref), [`SSJEconomySolution`](@ref), [`economy_ssj_jacobian`](@ref), [`steady_state`](@ref)
"""
function solve(econ::Economy, solver::SSJ;
               ss::Union{Nothing,MultiBlockSteadyState}=nothing,
               unknowns=nothing,
               targets=nothing,
               shocks=nothing,
               exogenous=nothing,
               params::AbstractDict=Dict{Symbol,Float64}(),
               observables::Union{Nothing,AbstractVector{Symbol}}=nothing,
               rho::Union{Nothing,Real}=nothing,
               sigma::Union{Nothing,Real}=nothing,
               kwargs...)
    _require_ssj_capable(econ)

    U_arg = !isempty(solver.unknowns) ? solver.unknowns : unknowns
    G_arg = !isempty(solver.targets) ? solver.targets : targets
    Z_arg = !isempty(solver.shocks) ? solver.shocks : shocks

    ge = _econ_ge_defaults(econ; unknowns=U_arg, targets=G_arg, shocks=Z_arg, exogenous=exogenous)
    isempty(ge.unknowns) && throw(SpecificationError(
        "solve(econ, SSJ()): no GE `unknowns` declared on economy `:$(econ.name)` or passed to `SSJ(; unknowns=..., targets=..., shocks=...)`.";
        context="solve"))
    isempty(ge.targets) && throw(SpecificationError(
        "solve(econ, SSJ()): no GE `targets` declared."; context="solve"))
    isempty(ge.shocks) && throw(SpecificationError(
        "solve(econ, SSJ()): no GE `shocks` declared."; context="solve"))

    ss_use = ss === nothing ? steady_state(econ; unknowns=ge.unknowns, targets=ge.targets,
                                           exogenous=ge.exogenous, params=params, kwargs...) : ss

    all_p = _econ_all_params(econ, params)
    # Build steady-state exogenous seed dict (unknowns + shocks + extra exog)
    exog_ss = copy(ge.exogenous)
    for u in ge.unknowns
        haskey(ss_use.aggregates, u) && (exog_ss[u] = ss_use.aggregates[u])
    end
    for z in ge.shocks
        haskey(ss_use.aggregates, z) && (exog_ss[z] = ss_use.aggregates[z])
    end

    Th = solver.T_horizon
    rho_def = rho !== nothing ? Float64(rho) :
              Float64(get(ge.meta, :shock_rho, get(all_p, :rho_z, get(all_p, :rho_e, 0.9))))
    sig_def = sigma !== nothing ? Float64(sigma) :
              Float64(get(ge.meta, :shock_sigma, get(all_p, :sigma_z, get(all_p, :sigma_e, 1.0))))

    has_shannon_blk = solver.endogenous_gain &&
                      any(b -> block_information(b, all_p) isa Shannon, econ.blocks)

    # Compute block Jacobians via endogenous-gain HANK-RI fixed point or single-pass SSJ
    ssj_res = if has_shannon_blk
        _endogenous_gain_ssj_jacobian(
            econ, Th, ge.unknowns, ge.targets, ge.shocks,
            exog_ss, all_p, solver.eps, rho_def, sig_def,
            solver.ri_tol, solver.ri_max_iter, ss_use,
        )
    else
        _ssj_jacobian_from_ss(
            econ, ss_use, Th, ge.unknowns, ge.targets, ge.shocks,
            exog_ss, all_p, solver.eps,
        )
    end

    # Determine observable list (all non-target, non-shock aggregate DAG variables in canonical order)
    tgt_set = Set{Symbol}(ge.targets)
    shk_set = Set{Symbol}(ge.shocks)
    obs_syms = if observables !== nothing
        Symbol[observables...]
    else
        out_o = Symbol[]
        seen_o = Set{Symbol}()
        for u in ge.unknowns
            if !(u in seen_o)
                push!(out_o, u); push!(seen_o, u)
            end
        end
        for b in econ.blocks
            for o in block_ports(b).outputs
                if !(o in tgt_set) && !(o in shk_set) && !(o in seen_o)
                    push!(out_o, o); push!(seen_o, o)
                end
            end
        end
        out_o
    end
    isempty(obs_syms) && (obs_syms = copy(ge.unknowns))

    # Propagate AR(1) impulse for each shock
    nZ = length(ge.shocks)
    nU = length(ge.unknowns)

    irf_paths = Dict{Symbol,Dict{Symbol,Vector{Float64}}}()
    irf_tensor = zeros(Float64, length(obs_syms), nZ, Th)

    for (iz, zsym) in enumerate(ge.shocks)
        dZ_stack = zeros(Float64, nZ * Th)
        for t in 1:Th
            dZ_stack[(iz - 1) * Th + t] = sig_def * (rho_def^(t - 1))
        end
        dU_stack = ssj_res.G_U * dZ_stack
        p_map = Dict{Symbol,Vector{Float64}}()
        for (iu, u) in enumerate(ge.unknowns)
            p_map[u] = dU_stack[((iu - 1) * Th + 1):(iu * Th)]
        end
        p_map[zsym] = dZ_stack[((iz - 1) * Th + 1):(iz * Th)]
        for (io, osym) in enumerate(obs_syms)
            if haskey(p_map, osym)
                vec_o = p_map[osym]
            else
                vec_o = zeros(Float64, Th)
                for (iu, u) in enumerate(ge.unknowns)
                    J_ou = get(ssj_res.total_J, (osym, u), nothing)
                    J_ou === nothing || mul!(vec_o, J_ou, p_map[u], 1.0, 1.0)
                end
                J_oz = get(ssj_res.total_J, (osym, zsym), nothing)
                J_oz === nothing || mul!(vec_o, J_oz, p_map[zsym], 1.0, 1.0)
                p_map[osym] = vec_o
            end
            @inbounds for t in 1:Th
                irf_tensor[io, iz, t] = vec_o[t]
            end
        end
        irf_paths[zsym] = p_map
    end

    # Multi-variable Ho-Kalman state-space realization with exact Riesz-Schur
    # causal decoupling (never rescaling eigenvalues; #1129).
    n_obs = length(obs_syms)
    irf_seq = [Matrix{Float64}(irf_tensor[:, :, t]) for t in 1:Th]
    k = max(min(solver.n_reduced, div(Th, 2) - 1), 1)
    G1, impact, _, eu, eig, C_obs, D_obs = _ssj_realize_stable_mats(
        irf_seq, n_obs, nZ, k; T_horizon=Th)
    ev = _ssj_explained_variance(ssj_res.H_U, k)

    return SSJEconomySolution{Float64,typeof(econ)}(
        econ, ss_use, ge.unknowns, ge.targets, ge.shocks, Th,
        ssj_res.H_U, ssj_res.H_Z, ssj_res.G_U, ssj_res.total_J,
        G1, impact, C_obs, D_obs,
        [string(s) for s in obs_syms], [string(s) for s in ge.shocks],
        ComplexF64.(eig), eu, ev, irf_paths)
end

function _extract_1d_discrete_ha_system(
    b::AbstractAgentBlock,
    econ::Economy,
    distribution::Symbol,
    caller::String,
)
    all_p = _econ_all_params(econ)
    ge = _econ_ge_defaults(econ)
    if b isa DiscreteHAAgentBlock
        b.grid.n_dims == 1 || throw(SpecificationError(
            "$caller: requires a single 1-asset discrete HA agent block.";
            context="solve"))
        p_hh = copy(b.params)
        merge!(p_hh, all_p)
        hh = HouseholdSystem{Float64}(
            b.individual, b.income, b.grid,
            Pair{Symbol,Function}[:K => _agg_var1],
            p_hh; model=b.model, distribution=distribution)
        return hh, p_hh, block_name(b)
    elseif b isa AgentBlock
        ir = b.ir
        (!any(s -> s.discrete, ir.states) && ir.clock === :discrete &&
         ir.horizon === :infinite && count(s -> !s.discrete, ir.states) == 1) ||
            throw(SpecificationError(
                "$caller: requires a single 1-asset discrete infinite-horizon HA `@agent` block.";
                context="solve"))
        raw_proc = isempty(ir.processes) ? nothing : ir.processes[1].second
        raw_proc isa AbstractEndogenousProcess && throw(SpecificationError(
            "$caller: endogenous-Markov `@agent` blocks require `solve(econ, SSJ())` or `transition(econ, ...)`.";
            context="solve"))
        st = only([s for s in ir.states if !s.discrete])
        sname, proc_disc = _agent_discretize_shocks(ir)
        inc = proc_disc isa IncomeProcess ? proc_disc :
              IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
        ck = _get_compiled_agent_kernels(b, all_p)
        regs = Vector{Float64}(undef, max(1, ck.max_regs))
        θ = _agent_eval_params(ir, ck, all_p, regs)
        beta = _agent_eval_discount(ir, ck, θ, regs)
        k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.ctrl_or_state_trans_kernel::TapeKernel
        v_tmpl = zeros(Float64, length(ck.vnames))
        for inp in ir.inputs
            v_tmpl[ck.vidx[inp]] = inp === :w ? 1.0 : (inp === :r ? 0.02 : get(ge.exogenous, inp, 0.0))
        end
        idx_a = ck.vidx[st.name]
        idx_e = sname === nothing ? 0 : get(ck.vidx, sname, 0)
        idx_c = isempty(ir.controls) ? 0 : ck.vidx[ir.controls[1]]
        probe_in = Dict{Symbol,Float64}(:r => 0.02, :w => 1.0)
        merge!(probe_in, ge.exogenous)
        egm_low = _agent_try_lower_discrete_1d_egm(
            ir, st, ck, θ, beta, k_trans, v_tmpl, probe_in, inc.states, idx_a, idx_e, idx_c, regs)
        egm_low === nothing && throw(SpecificationError(
            "$caller: `@agent :$(ir.name)` does not lower to a 1-asset CRRA/log EGM household problem.";
            context="solve"))
        model_sym = (:r in ge.unknowns && !(:K in ge.unknowns)) ? :huggett : :aiyagari
        rho_z = Float64(get(ge.meta, :shock_rho, get(all_p, :rho_z, get(all_p, :ρ_z, get(all_p, :rho_e, 0.95)))))
        sigma_z = Float64(get(ge.meta, :shock_sigma, get(all_p, :sigma_z, get(all_p, :σ_z, get(all_p, :sigma_e, 0.007)))))
        p_hh = copy(all_p)
        p_hh[:alpha] = get(all_p, :alpha, get(all_p, :α, 0.36))
        p_hh[:delta] = get(all_p, :delta, get(all_p, :δ, 0.025))
        p_hh[:Z] = get(ge.exogenous, :Z, get(all_p, :Z, 1.0))
        p_hh[:L] = get(all_p, :L, get(all_p, :L_bar, 1.0))
        p_hh[:rho_z] = rho_z
        p_hh[:sigma_z] = sigma_z
        hh = HouseholdSystem{Float64}(
            egm_low.ip, inc, egm_low.grid,
            Pair{Symbol,Function}[:K => _agg_var1],
            p_hh; model=model_sym, distribution=distribution)
        return hh, p_hh, block_name(b)
    end
    throw(SpecificationError(
        "$caller: requires a single 1-asset discrete HA agent block (`DiscreteHAAgentBlock` or `@agent`).";
        context="solve"))
end

function _symexpr_has_var_offset(se::SymExpr, vname::Symbol, pred)
    if (se.kind === :var || se.kind === :ref) && se.val isa Tuple && length(se.val) == 2
        if se.val[1] === vname && pred(se.val[2])
            return true
        end
    end
    for arg in se.args
        _symexpr_has_var_offset(arg, vname, pred) && return true
    end
    return false
end

function _econ_capital_is_end_of_period(econ::Economy)::Bool
    for blk_raw in econ.blocks
        b = _econ_unwrap_block(blk_raw)
        if b isa EquationBlock
            for eq in b.ir.equations
                # If `:K` appears lagged (`K[t-1]`) in a firm/factor-price block, then `:K`
                # represents end-of-period capital chosen at `t` (matching `SSJ` & `transition`).
                if _symexpr_has_var_offset(eq.lhs, :K, off -> off < 0) ||
                   _symexpr_has_var_offset(eq.rhs, :K, off -> off < 0)
                    return true
                end
            end
        elseif !(b isa AbstractAgentBlock)
            # Preset/custom production blocks (e.g. `Presets.krusell_smith()`'s
            # `cobb_douglas_firm_block`) also treat `:K` as end-of-period capital in SSJ.
            if :K in block_inputs(b)
                return true
            end
        end
    end
    return false
end

function solve(econ::Economy, solver::Reiter; ss=nothing,
               capital_timing::Symbol=:auto, kwargs...)
    capital_timing in (:auto, :end_of_period, :predetermined) || throw(ArgumentError(
        "solve(econ, Reiter()): capital_timing must be :auto, :end_of_period, or :predetermined; got :$capital_timing."))
    agent_blks = [_econ_unwrap_block(b) for b in econ.blocks if b isa AbstractAgentBlock]
    (length(agent_blks) == 1 && has_capability(agent_blks[1], HasReiter)) ||
        throw(SpecificationError(
            "solve(econ, Reiter()): requires a single 1-asset discrete HA agent block with `HasReiter` capability.";
            context="solve"))
    hh, p_hh, bname = _extract_1d_discrete_ha_system(
        agent_blks[1], econ, solver.distribution, "solve(econ, Reiter())")
    spec = _wrap_ha_spec(hh;
                         params=[:alpha, :delta, :rho_z, :sigma_z],
                         param_values=Dict{Symbol,Float64}(
                             :alpha => get(p_hh, :alpha, 0.36),
                             :delta => get(p_hh, :delta, 0.025),
                             :rho_z => get(p_hh, :rho_z, 0.95),
                             :sigma_z => get(p_hh, :sigma_z, 0.007)))
    ha_ss_raw = ss isa MultiBlockSteadyState && haskey(ss.block_states, bname) && ss.block_states[bname] isa HASteadyState ?
                ss.block_states[bname]::HASteadyState{Float64} : nothing
    ha_ss = (solver.distribution === :winberry && ha_ss_raw !== nothing &&
             ha_ss_raw.parametric === nothing) ? nothing : ha_ss_raw
    ha_sol = _ha_solve(spec; method=:reiter, ss=ha_ss, n_reduced=solver.n_reduced,
                       hh_solver=solver.hh_solver, n_moments=solver.n_moments,
                       n_quad=solver.n_quad, kwargs...)
    # Align `K` observable row with end-of-period capital when the Economy DAG defines
    # `K` as end-of-period savings (`K[t-1]` in production, `A[t] - K[t] = 0`; #1137).
    # In `irf(::HADSGESolution)`, h=1 is `D_obs` and h>=2 is `C_obs * G1^(h-2) * B`, so
    # advancing predetermined `K_t = K_loading' d̃_t` to end-of-period `K_t^{end} = K_{t+1}^{pre}`
    # sets `D_end = C_pre * B` and `C_end = C_pre * G1`.
    shift_K = (capital_timing === :end_of_period) ||
              (capital_timing === :auto && _econ_capital_is_end_of_period(econ))
    if shift_K
        k_idx = findfirst(==("K"), ha_sol.variables)
        if k_idx !== nothing && iszero(@view ha_sol.D_obs[k_idx, :])
            C_new = copy(ha_sol.C_obs)
            D_new = copy(ha_sol.D_obs)
            C_pre = reshape(ha_sol.C_obs[k_idx, :], 1, :)
            D_new[k_idx, :] .= vec(C_pre * ha_sol.linear_solution.impact)
            C_new[k_idx, :] .= vec(C_pre * ha_sol.linear_solution.G1)
            return HADSGESolution{Float64}(
                ha_sol.steady_state, ha_sol.linear_solution, ha_sol.method,
                ha_sol.spec, ha_sol.reduction_basis, ha_sol.n_full_states,
                ha_sol.n_reduced, ha_sol.explained_variance, ha_sol.jacobians,
                C_new, D_new, ha_sol.obs_names)
        end
    end
    return ha_sol
end

function solve(econ::Economy, solver::KrusellSmith; ss=nothing, kwargs...)
    agent_blks = [_econ_unwrap_block(b) for b in econ.blocks if b isa AbstractAgentBlock]
    length(agent_blks) == 1 ||
        throw(SpecificationError(
            "solve(econ, KrusellSmith()): requires a single 1-asset discrete HA agent block.";
            context="solve"))
    dist_mode = agent_blks[1] isa DiscreteHAAgentBlock ? (agent_blks[1]::DiscreteHAAgentBlock).distribution : :young
    hh, p_hh, bname = _extract_1d_discrete_ha_system(
        agent_blks[1], econ, dist_mode, "solve(econ, KrusellSmith())")
    spec = _wrap_ha_spec(hh;
                         params=[:alpha, :delta, :rho_z, :sigma_z],
                         param_values=Dict{Symbol,Float64}(
                             :alpha => get(p_hh, :alpha, 0.36),
                             :delta => get(p_hh, :delta, 0.025),
                             :rho_z => get(p_hh, :rho_z, 0.95),
                             :sigma_z => get(p_hh, :sigma_z, 0.007)))
    ha_ss = ss isa MultiBlockSteadyState && haskey(ss.block_states, bname) && ss.block_states[bname] isa HASteadyState ?
            ss.block_states[bname]::HASteadyState{Float64} : nothing
    return _ha_solve(spec; method=:krusell_smith, ss=ha_ss,
                     T_sim=solver.T_sim, T_burn=solver.T_burn,
                     max_outer=solver.max_outer, seed=solver.seed,
                     rho_z=get(p_hh, :rho_z, 0.95),
                     sigma_z=get(p_hh, :sigma_z, 0.007), kwargs...)
end

function _multi_block_solve(econ::Economy; method::Symbol=:auto, ss=nothing, kwargs...)
    if method === :auto || method === :ssj
        T_h = get(kwargs, :T_horizon, 40)
        n_r = get(kwargs, :n_reduced, 10)
        return solve(econ, SSJ(; T_horizon=T_h, n_reduced=n_r); ss=ss, kwargs...)
    elseif method === :reiter
        return solve(econ, Reiter(; n_reduced=get(kwargs, :n_reduced, 30),
                                  distribution=get(kwargs, :distribution, :young),
                                  n_moments=get(kwargs, :n_moments, 3),
                                  n_quad=get(kwargs, :n_quad, 4)); ss=ss, kwargs...)
    elseif method === :winberry
        return solve(econ, Reiter(; n_reduced=get(kwargs, :n_reduced, 30),
                                  distribution=:winberry,
                                  n_moments=get(kwargs, :n_moments, 3),
                                  n_quad=get(kwargs, :n_quad, 4)); ss=ss, kwargs...)
    elseif method === :krusell_smith
        return solve(econ, KrusellSmith(); ss=ss, kwargs...)
    else
        throw(SpecificationError(
            "solve(::Economy): unsupported multi-block method `:$method`; pass a typed solver (`SSJ()`, `Reiter()`, `KrusellSmith()`).";
            context="solve"))
    end
end

# =============================================================================
# Multi-Block Deterministic Transition (MIT / Perfect Foresight)
# =============================================================================

function _multi_block_transition(
    econ::Economy,
    shock_path::Union{AbstractVecOrMat{<:Real},AbstractDict};
    ss::Union{Nothing,MultiBlockSteadyState}=nothing,
    n_periods::Union{Nothing,Int}=nothing,
    unknowns=nothing,
    targets=nothing,
    shocks=nothing,
    exogenous=nothing,
    params::AbstractDict=Dict{Symbol,Float64}(),
    max_iter::Union{Nothing,Int}=nothing,
    tol::Union{Nothing,Real}=nothing,
    damping::Union{Nothing,Real}=nothing,
    kwargs...,
)
    for b in econ.blocks
        has_capability(b, HasMITTransition) || throw(SpecificationError(
            "transition: block `:$(block_name(b))` lacks `HasMITTransition` capability.";
            context="transition"))
    end

    ge = _econ_ge_defaults(econ; unknowns=unknowns, targets=targets, shocks=shocks, exogenous=exogenous)
    ss_use = ss === nothing ? steady_state(econ; unknowns=ge.unknowns, targets=ge.targets,
                                           exogenous=ge.exogenous, params=params) : ss

    shock_dict = Dict{Symbol,Vector{Float64}}()
    T_len = 0
    if shock_path isa AbstractDict
        for (k, v) in shock_path
            vec_v = Float64.(v)
            shock_dict[Symbol(k)] = vec_v
            T_len = max(T_len, length(vec_v))
        end
    else
        sp = shock_path isa AbstractVector ? reshape(Float64.(shock_path), :, 1) : Matrix{Float64}(shock_path)
        T_len = n_periods === nothing ? size(sp, 1) : n_periods
        shk_syms = isempty(ge.shocks) ? Symbol[:Z] : ge.shocks
        for j in 1:min(size(sp, 2), length(shk_syms))
            shock_dict[shk_syms[j]] = sp[1:T_len, j]
        end
    end
    T_use = n_periods === nothing ? T_len : n_periods
    T_use >= 2 || throw(ArgumentError("transition: horizon must be >= 2, got $T_use."))

    # Fast-path single-agent preset MIT transition when available
    if unknowns === nothing && targets === nothing
        agent_blks = [_econ_unwrap_block(b) for b in econ.blocks if b isa AbstractAgentBlock]
        if length(agent_blks) == 1
            fast = _preset_mit_transition(agent_blks[1], econ, ss_use, shock_dict;
                                          max_iter=max_iter, tol=tol, damping=damping, kwargs...)
            fast !== nothing && return fast
        end
    end

    max_iter_eff = something(max_iter, 15)
    tol_eff = Float64(something(tol, 1e-5))
    damping_eff = Float64(something(damping, 0.7))

    order = validate_block_dag(econ.blocks)
    all_p = _econ_all_params(econ, params)

    function _eval_dag_paths(U_paths::Dict{Symbol,Vector{Float64}})
        paths = Dict{Symbol,Vector{Float64}}()
        for (k, v) in ge.exogenous
            paths[k] = fill(v, T_use)
        end
        for (k, v) in shock_dict
            paths[k] = copy(v)
        end
        for (k, v) in U_paths
            paths[k] = copy(v)
        end
        for idx in order
            blk = econ.blocks[idx]
            ports = block_ports(blk)
            inp_p = Dict{Symbol,Vector{Float64}}(
                inp => haskey(paths, inp) ? paths[inp] : fill(get(ss_use.aggregates, inp, 0.0), T_use)
                for inp in ports.inputs
            )
            out_p = block_transition(blk, inp_p, ss_use.aggregates, all_p, T_use)
            for out in ports.outputs
                paths[out] = Float64.(out_p[out])
            end
        end
        return paths
    end

    # Pure feed-forward transition (no unknowns)
    if isempty(ge.unknowns)
        paths = _eval_dag_paths(Dict{Symbol,Vector{Float64}}())
        return EconomyTransition{Float64,typeof(econ)}(
            econ, ss_use, paths, shock_dict, T_use, 0.0, true, nothing)
    end

    # Quasi-Newton / SSJ-Jacobian damped iteration over nonlinear DAG transition
    U = ge.unknowns
    G = ge.targets
    nU = length(U)
    U_paths = Dict{Symbol,Vector{Float64}}(
        u => fill(get(ss_use.aggregates, u, 1.0), T_use) for u in U
    )

    can_ssj = all(b -> has_capability(b, HasFakeNewsSSJ) || has_capability(b, HasMitSSJ) ||
                       has_capability(b, HasFlatResiduals), econ.blocks)
    H_U_fact = nothing
    if can_ssj
        exog_ss = copy(ge.exogenous)
        for u in U
            exog_ss[u] = get(ss_use.aggregates, u, 1.0)
        end
        for z in keys(shock_dict)
            exog_ss[z] = get(ss_use.aggregates, z, shock_dict[z][end])
        end
        shk_list = collect(Symbol, keys(shock_dict))
        ssj_res = _ssj_jacobian_from_ss(
            econ, ss_use, T_use, U, G, shk_list, exog_ss, all_p, 1e-4)
        H_U_fact = lu(ssj_res.H_U; check=false)
        # First-order warm start
        dZ_stack = zeros(Float64, length(shk_list) * T_use)
        for (iz, z) in enumerate(shk_list)
            z0 = get(ss_use.aggregates, z, shock_dict[z][end])
            for t in 1:T_use
                dZ_stack[(iz - 1) * T_use + t] = shock_dict[z][t] - z0
            end
        end
        dU0 = ssj_res.G_U * dZ_stack
        # Backtrack first-order warm start if it violates positivity of positive SS unknowns
        step_scale = 1.0
        for _ in 1:8
            ok = true
            for (iu, u) in enumerate(U)
                u_ss = get(ss_use.aggregates, u, 1.0)
                if u_ss > 0.0
                    sl = ((iu - 1) * T_use + 1):(iu * T_use)
                    if any(t -> u_ss + step_scale * dU0[sl[t]] <= 1e-4 * u_ss, 1:T_use)
                        ok = false
                        break
                    end
                end
            end
            ok && break
            step_scale *= 0.25
        end
        if step_scale >= 1e-5
            cand_U = Dict{Symbol,Vector{Float64}}(
                u => U_paths[u] .+ step_scale .* dU0[((iu - 1) * T_use + 1):(iu * T_use)]
                for (iu, u) in enumerate(U)
            )
            try
                _eval_dag_paths(cand_U)
                U_paths = cand_U
            catch
                # Fall back to steady-state initial guess if warm start leaves domain
            end
        end
    end

    paths = _eval_dag_paths(U_paths)
    r_vec = zeros(Float64, nU * T_use)
    for (ig, g) in enumerate(G)
        g0 = get(ss_use.aggregates, g, 0.0)
        r_vec[((ig - 1) * T_use + 1):(ig * T_use)] .= paths[g] .- g0
    end
    max_res = maximum(abs, r_vec)
    conv = max_res < tol_eff

    if !conv && H_U_fact !== nothing && issuccess(H_U_fact)
        for _ in 1:max_iter_eff
            delta = -(H_U_fact \ r_vec)
            alpha_step = damping_eff
            accepted = false
            for _ in 1:6
                cand_U = Dict{Symbol,Vector{Float64}}()
                domain_ok = true
                for (iu, u) in enumerate(U)
                    u_ss = get(ss_use.aggregates, u, 1.0)
                    cand_v = U_paths[u] .+ alpha_step .* delta[((iu - 1) * T_use + 1):(iu * T_use)]
                    if u_ss > 0.0 && any(x -> !isfinite(x) || x <= 1e-4 * u_ss, cand_v)
                        domain_ok = false
                        break
                    end
                    cand_U[u] = cand_v
                end
                if domain_ok
                    try
                        cand_paths = _eval_dag_paths(cand_U)
                        cand_r = zeros(Float64, nU * T_use)
                        for (ig, g) in enumerate(G)
                            g0 = get(ss_use.aggregates, g, 0.0)
                            cand_r[((ig - 1) * T_use + 1):(ig * T_use)] .= cand_paths[g] .- g0
                        end
                        cand_res = maximum(abs, cand_r)
                        if isfinite(cand_res) && cand_res <= max_res * 1.05
                            U_paths = cand_U
                            paths = cand_paths
                            r_vec = cand_r
                            max_res = cand_res
                            accepted = true
                            break
                        end
                    catch
                    end
                end
                alpha_step *= 0.5
            end
            !accepted && break
            if max_res < tol_eff
                conv = true
                break
            end
        end
    end

    return EconomyTransition{Float64,typeof(econ)}(
        econ, ss_use, paths, shock_dict, T_use, max_res, conv, nothing)
end

function transition(econ::Economy, shock_paths::AbstractDict; kwargs...)
    return _multi_block_transition(econ, shock_paths; kwargs...)
end

# =============================================================================
# True Sequence-Space OccBin on Heterogeneous-Agent Economies (Zero Stripping!)
# =============================================================================

function _eval_symexpr_params(se::SymExpr, params::AbstractDict{Symbol,<:Real})::Float64
    if se.kind === :const
        return Float64(se.val)
    elseif se.kind === :param || se.kind === :ident
        sym = se.val::Symbol
        haskey(params, sym) || throw(SpecificationError(
            "occbin_solve: unknown parameter `:$sym` in constraint bound expression.";
            context="occbin_solve"))
        return Float64(params[sym])
    elseif se.kind === :call
        op = se.val::Symbol
        vals = Float64[_eval_symexpr_params(a, params) for a in se.args]
        if op === :+
            length(vals) == 1 && return +vals[1]
            return sum(vals)
        elseif op === :-
            length(vals) == 1 && return -vals[1]
            length(vals) == 2 && return vals[1] - vals[2]
        elseif op === :*
            return prod(vals)
        elseif op === :/ && length(vals) == 2
            return vals[1] / vals[2]
        elseif op === :^ && length(vals) == 2
            return vals[1] ^ vals[2]
        elseif op === :exp && length(vals) == 1
            return exp(vals[1])
        elseif op === :log && length(vals) == 1
            return log(vals[1])
        elseif op === :sqrt && length(vals) == 1
            return sqrt(vals[1])
        elseif op === :abs && length(vals) == 1
            return abs(vals[1])
        elseif op === :min && !isempty(vals)
            return minimum(vals)
        elseif op === :max && !isempty(vals)
            return maximum(vals)
        end
        throw(SpecificationError(
            "occbin_solve: unsupported operator `:$op` in constraint bound expression.";
            context="occbin_solve"))
    end
    throw(SpecificationError(
        "occbin_solve: cannot evaluate constraint bound expression of kind `:$(se.kind)`.";
        context="occbin_solve"))
end

function _extract_ha_constraint_var(lhs::SymExpr)::Symbol
    if lhs.kind === :var || lhs.kind === :ref
        return (lhs.val::Tuple{Symbol,Int})[1]
    elseif lhs.kind === :ident
        return lhs.val::Symbol
    elseif lhs.kind === :call && lhs.val === :exp && !isempty(lhs.args)
        return _extract_ha_constraint_var(lhs.args[1])
    end
    throw(SpecificationError(
        "occbin_solve: cannot infer constrained variable from $lhs.";
        context="occbin_solve"))
end

function _multi_block_occbin_solve(
    econ::Economy,
    shock_path::AbstractVecOrMat{<:Real};
    ss::Union{Nothing,MultiBlockSteadyState}=nothing,
    n_periods::Int=size(shock_path, 1),
    max_iter::Int=100,
    curb_retrench::Bool=false,
    unknowns=nothing,
    targets=nothing,
    shocks=nothing,
    constrained_var::Union{Nothing,Symbol}=nothing,
    bound::Union{Nothing,Real}=nothing,
    direction::Symbol=:geq,
    target_eq::Union{Nothing,Symbol}=nothing,
    kwargs...,
)
    _require_ssj_capable(econ)
    ge = _econ_ge_defaults(econ; unknowns=unknowns, targets=targets, shocks=shocks)
    ss_use = ss === nothing ? steady_state(econ; unknowns=ge.unknowns, targets=ge.targets,
                                           exogenous=ge.exogenous) : ss
    all_p = _econ_all_params(econ)
    eval_env = Dict{Symbol,Float64}()
    for (k, v) in ss_use.aggregates
        eval_env[Symbol(k, "_ss")] = Float64(v)
    end
    for (k, v) in all_p
        eval_env[k] = Float64(v)
    end

    U = ge.unknowns
    G = ge.targets
    Z = ge.shocks

    # Extract one or more constraints from explicit keywords or economy @constraints
    con_specs = NamedTuple{(:cvar, :u_idx, :t_idx, :bval, :dx_bound, :dir, :x_ss),
                           Tuple{Symbol,Int,Int,Float64,Float64,Symbol,Float64}}[]
    if constrained_var !== nothing
        cvar = constrained_var
        bval = bound === nothing ? 0.0 : Float64(bound)
        dir = direction
        u_idx = findfirst(==(cvar), U)
        u_idx === nothing && throw(SpecificationError(
            "occbin_solve(::Economy): constrained variable `:$cvar` must be among GE unknowns `$U`.";
            context="occbin_solve"))
        t_idx = target_eq !== nothing ? findfirst(==(target_eq), G) : u_idx
        t_idx === nothing && (t_idx = u_idx)
        x_ss = get(ss_use.aggregates, cvar, 0.0)
        push!(con_specs, (cvar=cvar, u_idx=u_idx, t_idx=t_idx, bval=bval,
                          dx_bound=bval - x_ss, dir=dir, x_ss=x_ss))
    else
        all_cons = ConstraintIR[econ.ir.constraints...]
        for blk in econ.ir.blocks
            append!(all_cons, blk.constraints)
        end
        isempty(all_cons) && throw(SpecificationError(
            "occbin_solve(::Economy): no `@constraints` found on economy `:$(econ.name)` and no `constrained_var` keyword supplied.";
            context="occbin_solve"))
        for c in all_cons
            cvar = _extract_ha_constraint_var(c.lhs)
            bval_raw = _eval_symexpr_params(c.rhs, eval_env)
            is_log_v = c.lhs.kind === :call && c.lhs.val === :exp
            bval = _transform_occbin_bound(cvar, bval_raw, is_log_v)
            dir = c.op === :>= ? :geq : :leq
            u_idx = findfirst(==(cvar), U)
            u_idx === nothing && throw(SpecificationError(
                "occbin_solve(::Economy): constrained variable `:$cvar` must be among GE unknowns `$U`.";
                context="occbin_solve"))
            t_idx = c.target_eq !== nothing ? findfirst(==(c.target_eq), G) : u_idx
            t_idx === nothing && (t_idx = u_idx)
            x_ss = get(ss_use.aggregates, cvar, 0.0)
            push!(con_specs, (cvar=cvar, u_idx=u_idx, t_idx=t_idx, bval=bval,
                              dx_bound=bval - x_ss, dir=dir, x_ss=x_ss))
        end
    end

    Th = n_periods
    nc = length(con_specs)
    exog_ss = copy(ge.exogenous)
    for u in U
        exog_ss[u] = get(ss_use.aggregates, u, 0.0)
    end
    for z in Z
        exog_ss[z] = get(ss_use.aggregates, z, 0.0)
    end

    # Full sequence-space GE Jacobian INCLUDING the heterogeneous-agent block_jacobian!
    ssj_res = economy_ssj_jacobian(econ, Th; unknowns=U, targets=G, shocks=Z,
                                   exogenous=exog_ss, params=all_p, eps=1e-4)

    sp = shock_path isa AbstractVector ? reshape(Float64.(shock_path), :, 1) : Matrix{Float64}(shock_path)
    nU, nZ = length(U), length(Z)
    dZ = zeros(Float64, nZ * Th)
    for j in 1:min(size(sp, 2), nZ), t in 1:min(size(sp, 1), Th)
        dZ[(j - 1) * Th + t] = sp[t, j]
    end

    # Reference (unconstrained) linear path
    dU_lin = -(ssj_res.H_U \ (ssj_res.H_Z * dZ))

    # Sequence-space OccBin regime fixed-point iteration supporting 1 or multiple constraints
    bind = falses(Th, nc)
    dU_pw = copy(dU_lin)
    converged = false
    iters = 0
    seen = BitMatrix[]
    for iter in 1:max_iter
        iters = iter
        push!(seen, BitMatrix(bind))
        H_eff = copy(ssj_res.H_U)
        rhs = -(ssj_res.H_Z * dZ)
        for m in 1:nc
            cs = con_specs[m]
            for t in 1:Th
                if bind[t, m]
                    row = (cs.t_idx - 1) * Th + t
                    col = (cs.u_idx - 1) * Th + t
                    H_eff[row, :] .= 0.0
                    H_eff[row, col] = 1.0
                    rhs[row] = cs.dx_bound
                end
            end
        end
        dU_pw = H_eff \ rhs

        r_full_uncon = ssj_res.H_U * dU_pw .+ ssj_res.H_Z * dZ
        new_bind = copy(bind)
        for m in 1:nc
            cs = con_specs[m]
            x_level = cs.x_ss .+ @view(dU_pw[((cs.u_idx - 1) * Th + 1):(cs.u_idx * Th)])
            r_uncon = @view(r_full_uncon[((cs.t_idx - 1) * Th + 1):(cs.t_idx * Th)])
            tol_m = 1e-10 * max(1.0, abs(cs.bval))
            for t in 1:Th
                if !bind[t, m]
                    viol = cs.dir === :geq ? (x_level[t] < cs.bval - tol_m) : (x_level[t] > cs.bval + tol_m)
                    viol && (new_bind[t, m] = true)
                else
                    diag_s = ssj_res.H_U[(cs.t_idx - 1) * Th + t, (cs.u_idx - 1) * Th + t]
                    implied_dx = abs(diag_s) > 1e-12 ? (cs.dx_bound - r_uncon[t] / diag_s) : cs.dx_bound
                    implied_x = cs.x_ss + implied_dx
                    still_viol = cs.dir === :geq ? (implied_x < cs.bval - tol_m) : (implied_x > cs.bval + tol_m)
                    !still_viol && (new_bind[t, m] = false)
                end
            end
            if curb_retrench
                col_new = BitVector(new_bind[:, m])
                _apply_curb_retrench!(col_new, BitVector(bind[:, m]))
                new_bind[:, m] = col_new
            end
        end
        if new_bind == bind
            converged = true
            break
        end
        if any(v -> v == new_bind, seen)
            @warn "OccBin sequence-space guess-and-verify is oscillating; stopping without convergence."
            bind = new_bind
            converged = false
            break
        end
        bind = new_bind
    end

    # Assemble OccBinSolution across all unknowns (in T × nU format)
    lin_mat = zeros(Float64, Th, nU)
    pw_mat = zeros(Float64, Th, nU)
    ss_vec = Float64[get(ss_use.aggregates, u, 0.0) for u in U]
    for (iu, _) in enumerate(U)
        sl = ((iu - 1) * Th + 1):(iu * Th)
        lin_mat[:, iu] .= dU_lin[sl]
        pw_mat[:, iu] .= dU_pw[sl]
    end
    reg_hist = Matrix{Int}(bind)
    varnames = [string(u) for u in U]
    _zero_res = (yt, yl, yle, eps, p) -> zero(Float64)
    occ_eqs = _NamedEquation[_NamedEquation(u, u, :($u[t]), _zero_res) for u in U]
    occ_fns = Function[_zero_res for _ in U]
    occ_spec_base = _CompiledSpec{Float64}(
        U, Z, collect(Symbol, keys(all_p)), all_p,
        occ_eqs, occ_fns, 0, Int[], ss_vec)

    # Attach HA sequence-space IRF solver callback so irf(ha_sol, H) reproduces exact HA responses
    ha_irf_cb = let econ_c = econ, ss_c = ss_use, U_c = U, G_c = G, Z_c = Z,
                    sp_base = occ_spec_base, cv_c = constrained_var, bv_c = bound,
                    dir_c = direction, teq_c = target_eq
        (horizon::Int, shock, shock_size::Real, mi::Int, cr::Bool, _ant::Bool) -> begin
            s_idx = _resolve_occbin_shock(shock, sp_base, "irf")
            sp_irf = zeros(Float64, horizon, length(Z_c))
            horizon >= 1 && (sp_irf[1, s_idx] = Float64(shock_size))
            sol_irf = _multi_block_occbin_solve(
                econ_c, sp_irf;
                ss=ss_c, n_periods=horizon, max_iter=mi, curb_retrench=cr,
                unknowns=U_c, targets=G_c, shocks=Z_c,
                constrained_var=cv_c, bound=bv_c, direction=dir_c, target_eq=teq_c)
            OccBinIRF{Float64}(
                sol_irf.linear_path, sol_irf.piecewise_path, sol_irf.regime_history,
                sol_irf.varnames, string(Z_c[s_idx]))
        end
    end
    occ_spec = _attach_occbin_irf_callback(occ_spec_base, ha_irf_cb)

    occ_cons = OccBinConstraint{Float64}[
        let op_sym = cs.dir === :geq ? :(>=) : :(<=)
            OccBinConstraint{Float64}(
                Expr(:call, op_sym, :($(cs.cvar)[t]), cs.bval),
                cs.cvar, cs.bval, cs.dir, :($(cs.cvar)[t] = $(cs.bval)))
        end
        for cs in con_specs
    ]
    return OccBinSolution{Float64}(
        lin_mat, pw_mat, ss_vec, reg_hist, converged, iters, occ_spec, varnames, occ_cons)
end

# =============================================================================
# ABCD & DSGE-VAR dispatches on SSJEconomySolution (#1136)
# =============================================================================

function to_abcd(sol::SSJEconomySolution{T},
                 observables::AbstractVector=Symbol[];
                 measurement_error=nothing,
                 reduction::Symbol=:predetermined,
                 tol::Real=1e-10) where {T<:AbstractFloat}
    _validate_abcd_reduction(reduction, (:predetermined, :minimal, :none))
    G1 = sol.G1
    impact = sol.impact
    n_sys = size(G1, 1)
    agg_names = sol.obs_names
    agg_syms = Symbol.(agg_names)

    if isempty(observables)
        obs_idx = collect(1:length(agg_syms))
        obs_names = copy(agg_names)
    else
        obs_idx, obs_names = _resolve_abcd_observables(agg_syms, agg_syms, observables)
    end
    C_raw = Matrix{T}(sol.C_obs[obs_idx, :])
    D_raw = Matrix{T}(sol.D_obs[obs_idx, :])

    d_obs = zeros(T, length(obs_names))
    for (i, nm) in enumerate(obs_names)
        sym = Symbol(nm)
        if haskey(sol.steady_state.aggregates, sym)
            d_obs[i] = T(sol.steady_state.aggregates[sym])
        elseif haskey(sol.steady_state.prices, sym)
            d_obs[i] = T(sol.steady_state.prices[sym])
        end
    end

    idx = if reduction === :none
        collect(1:n_sys)
    else
        findall(j -> norm(@view G1[:, j]) > T(tol) || norm(@view C_raw[:, j]) > T(tol), 1:n_sys)
    end
    isempty(idx) && (idx = collect(1:n_sys))

    A = Matrix{T}(G1[idx, idx])
    B = Matrix{T}(impact[idx, :])
    C = Matrix{T}(C_raw[:, idx])
    D = Matrix{T}(D_raw)
    c_state = zeros(T, length(idx))
    snames = String["ssj_s$k" for k in idx]
    shock_names = isempty(sol.shock_names) ? String["shock_$k" for k in 1:size(B, 2)] : copy(sol.shock_names)

    return _finalize_abcd(A, B, C, D, c_state, d_obs, snames, obs_names, shock_names;
                          reduction=reduction, measurement_error=measurement_error, tol=tol)
end

function dsge_var_prior(
    sol::SSJEconomySolution,
    p::Int,
    lambda::Real,
    T_obs::Int;
    observables=nothing,
    include_intercept::Bool=true,
    measurement_jitter::Real=1e-8,
)
    obs_vec = observables === nothing ? Symbol[] :
              (observables isa AbstractVector ? observables : [observables])
    abcd = to_abcd(sol, obs_vec)
    return dsge_var_prior(abcd, p, lambda, T_obs;
                          observables=nothing,
                          include_intercept=include_intercept,
                          measurement_jitter=measurement_jitter)
end

function marginal_likelihood(
    sol::SSJEconomySolution,
    Y::AbstractMatrix,
    p::Int,
    lambda::Real;
    observables=nothing,
    include_intercept::Bool=true,
    measurement_jitter::Real=1e-8,
)
    _validate_data(Y, "Y")
    p >= 1 || throw(ArgumentError("Lag order p must be >= 1; got $p"))
    T_raw = size(Y, 1)
    T_raw > p || throw(ArgumentError("Not enough observations (T=$T_raw) for p=$p lags"))
    prior = dsge_var_prior(sol, p, lambda, T_raw - p;
                           observables=observables,
                           include_intercept=include_intercept,
                           measurement_jitter=measurement_jitter)
    return marginal_likelihood(prior, Y)
end

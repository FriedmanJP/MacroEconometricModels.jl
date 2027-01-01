# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Unified structural estimation container (`EstimationProblem`), typed estimator
structs (`MLE`, `SMC`, `SMC2`, `RWMH`, `DSGEVAR`, `IRFMatching`, `SMM`,
`AnalyticalGMM`), partitioned AD likelihood evaluator (`PartitionedLikelihood`),
RI joint estimation integration, and unified empirical verbs (`estimate`,
`estimate_mode`, `identify`, `check_invertibility`, `smoother`,
`historical_decomposition`, `marginal_likelihood`, `posterior_predictive`,
`forecast`, `implied_cg_slope`) (`DSL-04`, #1000).
"""

# =============================================================================
# Typed Estimator Structs (<: AbstractEstimator)
# =============================================================================

"""
    MLE(; optimizer=:lbfgs, transform=true, f_reltol=1e-8, max_iter=500) <: AbstractEstimator

Maximum-likelihood and posterior-mode estimator using exact `ForwardDiff`
gradients where available.

# Fields
- `optimizer::Symbol`: numerical optimization algorithm (`:lbfgs`, `:bfgs`, or `:nelder_mead`; default `:lbfgs`).
- `transform::Bool`: optimize in unconstrained transformed parameter space (default `true`).
- `f_reltol::Float64`: relative objective-change convergence tolerance (default `1e-8`).
- `max_iter::Int`: maximum number of optimizer iterations (default `500`).
"""
struct MLE <: AbstractEstimator
    optimizer::Symbol
    transform::Bool
    f_reltol::Float64
    max_iter::Int

    function MLE(; optimizer::Symbol=:lbfgs, transform::Bool=true,
                 f_reltol::Real=1e-8, max_iter::Int=500)
        optimizer in (:lbfgs, :bfgs, :nelder_mead) || throw(ArgumentError(
            "MLE: optimizer must be :lbfgs, :bfgs, or :nelder_mead, got :$optimizer."))
        f_reltol > 0 || throw(ArgumentError("MLE: f_reltol must be > 0."))
        max_iter >= 1 || throw(ArgumentError("MLE: max_iter must be >= 1."))
        new(optimizer, transform, Float64(f_reltol), max_iter)
    end
end

"""
    SMC(; n_smc=500, n_mh_steps=1, ess_target=0.5, n_blocks=1,
          max_stages=500, min_dphi=1e-10) <: AbstractEstimator

Herbst & Schorfheide (2014) tempered Sequential Monte Carlo estimator.

# Fields
- `n_smc::Int`: number of SMC parameter particles (default `500`).
- `n_mh_steps::Int`: Metropolis-Hastings mutation steps per tempering stage (default `1`).
- `ess_target::Float64`: adaptive tempering target ESS fraction in `(0, 1)` (default `0.5`).
- `n_blocks::Int`: number of randomized parameter blocks per mutation step (default `1`).
- `max_stages::Int`: maximum number of tempering stages (default `500`).
- `min_dphi::Float64`: minimum tempering increment before forcing progression (default `1e-10`).
"""
struct SMC <: AbstractEstimator
    n_smc::Int
    n_mh_steps::Int
    ess_target::Float64
    n_blocks::Int
    max_stages::Int
    min_dphi::Float64

    function SMC(; n_smc::Int=500, n_mh_steps::Int=1, ess_target::Real=0.5,
                 n_blocks::Int=1, max_stages::Int=500, min_dphi::Real=1e-10)
        n_smc >= 2 || throw(ArgumentError("SMC: n_smc must be >= 2."))
        n_mh_steps >= 1 || throw(ArgumentError("SMC: n_mh_steps must be >= 1."))
        0 < ess_target < 1 || throw(ArgumentError("SMC: ess_target must lie in (0, 1)."))
        n_blocks >= 1 || throw(ArgumentError("SMC: n_blocks must be >= 1."))
        new(n_smc, n_mh_steps, Float64(ess_target), n_blocks, max_stages, Float64(min_dphi))
    end
end

"""
    SMC2(; n_smc=200, n_particles=200, n_mh_steps=1, ess_target=0.5, n_blocks=1,
           delayed_acceptance=false, n_screen=nothing, max_stages=500,
           min_dphi=1e-10) <: AbstractEstimator

Chopin, Jacob & Papaspiliopoulos (2013) SMC² estimator for nonlinear models.

# Fields
- `n_smc::Int`: number of outer parameter particles (default `200`).
- `n_particles::Int`: number of inner state particles per parameter particle (default `200`).
- `n_mh_steps::Int`: PMMH rejuvenation steps per stage (default `1`).
- `ess_target::Float64`: target effective sample size fraction in `(0, 1)` (default `0.5`).
- `n_blocks::Int`: number of parameter mutation blocks (default `1`).
- `delayed_acceptance::Bool`: enable cheap-likelihood delayed-acceptance screening (default `false`).
- `n_screen::Union{Nothing,Int}`: optional inner particle count used during delayed-acceptance screening (default `nothing`).
- `max_stages::Int`: maximum number of tempering stages (default `500`).
- `min_dphi::Float64`: minimum tempering increment (default `1e-10`).
"""
struct SMC2 <: AbstractEstimator
    n_smc::Int
    n_particles::Int
    n_mh_steps::Int
    ess_target::Float64
    n_blocks::Int
    delayed_acceptance::Bool
    n_screen::Union{Nothing,Int}
    max_stages::Int
    min_dphi::Float64

    function SMC2(; n_smc::Int=200, n_particles::Int=200, n_mh_steps::Int=1,
                  ess_target::Real=0.5, n_blocks::Int=1,
                  delayed_acceptance::Bool=false,
                  n_screen::Union{Nothing,Int}=nothing,
                  max_stages::Int=500, min_dphi::Real=1e-10)
        n_smc >= 2 || throw(ArgumentError("SMC2: n_smc must be >= 2."))
        n_particles >= 2 || throw(ArgumentError("SMC2: n_particles must be >= 2."))
        n_mh_steps >= 1 || throw(ArgumentError("SMC2: n_mh_steps must be >= 1."))
        0 < ess_target < 1 || throw(ArgumentError("SMC2: ess_target must lie in (0, 1)."))
        n_blocks >= 1 || throw(ArgumentError("SMC2: n_blocks must be >= 1."))
        new(n_smc, n_particles, n_mh_steps, Float64(ess_target), n_blocks,
            delayed_acceptance, n_screen, max_stages, Float64(min_dphi))
    end
end

"""
    RWMH(; n_draws=2000, burnin=500, n_chains=1, keep_burnin=false,
           proposal=:adaptive, proposal_scale=0.05, adapt_interval=100,
           transform=true) <: AbstractEstimator

Adaptive Random-Walk Metropolis-Hastings Bayesian estimator.

# Fields
- `n_draws::Int`: total MCMC draws per chain (default `2000`).
- `burnin::Int`: initial burn-in draws discarded per chain (default `500`).
- `n_chains::Int`: number of parallel MCMC chains (default `1`).
- `keep_burnin::Bool`: retain burn-in draws in the returned posterior (default `false`).
- `proposal::Symbol`: proposal covariance strategy (`:adaptive` or `:mode`; default `:adaptive`).
- `proposal_scale::Float64`: proposal step-size scaling factor (default `0.05`).
- `adapt_interval::Int`: iteration interval for proposal covariance adaptation (default `100`).
- `transform::Bool`: sample in unconstrained transformed parameter space (default `true`).
"""
struct RWMH <: AbstractEstimator
    n_draws::Int
    burnin::Int
    n_chains::Int
    keep_burnin::Bool
    proposal::Symbol
    proposal_scale::Float64
    adapt_interval::Int
    transform::Bool

    function RWMH(; n_draws::Int=2000, burnin::Int=500, n_chains::Int=1,
                  keep_burnin::Bool=false, proposal::Symbol=:adaptive,
                  proposal_scale::Real=0.05, adapt_interval::Int=100,
                  transform::Bool=true)
        n_draws >= 2 || throw(ArgumentError("RWMH: n_draws must be >= 2."))
        burnin >= 0 && burnin < n_draws || throw(ArgumentError("RWMH: 0 <= burnin < n_draws required."))
        n_chains >= 1 || throw(ArgumentError("RWMH: n_chains must be >= 1."))
        proposal in (:adaptive, :mode) || throw(ArgumentError(
            "RWMH: proposal must be :adaptive or :mode, got :$proposal."))
        proposal_scale > 0 || throw(ArgumentError("RWMH: proposal_scale must be > 0."))
        adapt_interval >= 1 || throw(ArgumentError("RWMH: adapt_interval must be >= 1."))
        new(n_draws, burnin, n_chains, keep_burnin, proposal,
            Float64(proposal_scale), adapt_interval, transform)
    end
end

"""
    DSGEVAR(; p=4, lambda=1.0, method=:rwmh, include_intercept=true,
              measurement_jitter=1e-8, n_draws=400, burnin=150,
              n_particles=150, step_scale=0.05) <: AbstractEstimator

Del Negro & Schorfheide (2004) Bayesian DSGE-VAR(``\\lambda``) estimator supporting both
representative-agent and heterogeneous-agent structural models.

# Fields
- `p::Int`: VAR lag order (default `4`).
- `lambda::Union{Symbol,Float64}`: DSGE prior weight (`:auto`, finite positive real, or `Inf`; default `1.0`).
- `method::Symbol`: structural parameter posterior sampler (`:rwmh` or `:smc`; default `:rwmh`).
- `include_intercept::Bool`: include a constant intercept in the VAR design matrix (default `true`).
- `measurement_jitter::Float64`: diagonal regularization for singular innovation covariances (default `1e-8`).
- `n_draws::Int`: number of posterior draws (default `400`).
- `burnin::Int`: RWMH burn-in draws discarded (default `150`).
- `n_particles::Int`: SMC particle count when `method === :smc` (default `150`).
- `step_scale::Float64`: RWMH proposal scale in unconstrained space (default `0.05`).
"""
struct DSGEVAR <: AbstractEstimator
    p::Int
    lambda::Union{Symbol,Float64}
    method::Symbol
    include_intercept::Bool
    measurement_jitter::Float64
    n_draws::Int
    burnin::Int
    n_particles::Int
    step_scale::Float64

    function DSGEVAR(; p::Int=4, lambda::Union{Symbol,Real}=1.0,
                     method::Symbol=:rwmh, include_intercept::Bool=true,
                     measurement_jitter::Real=1e-8, n_draws::Int=400,
                     burnin::Int=150, n_particles::Int=150, step_scale::Real=0.05)
        p >= 1 || throw(ArgumentError("DSGEVAR: lag order p must be >= 1."))
        lam = lambda isa Symbol ? lambda : Float64(lambda)
        method in (:rwmh, :smc) || throw(ArgumentError("DSGEVAR: method must be :rwmh or :smc."))
        new(p, lam, method, include_intercept, Float64(measurement_jitter),
            n_draws, burnin, n_particles, Float64(step_scale))
    end
end

"""
    IRFMatching(; horizon=20, weighting=:diagonal, optimizer=:lbfgs,
                  max_iter=500) <: AbstractEstimator

Impulse-response matching estimator minimizing weighted quadratic distance
between structural and empirical IRFs.

# Fields
- `horizon::Int`: impulse-response matching horizon (default `20`).
- `weighting::Symbol`: weighting matrix scheme (`:identity`, `:diagonal`, or `:optimal`; default `:diagonal`).
- `optimizer::Symbol`: numerical optimization algorithm (default `:lbfgs`).
- `max_iter::Int`: maximum number of optimizer iterations (default `500`).
"""
struct IRFMatching <: AbstractEstimator
    horizon::Int
    weighting::Symbol
    optimizer::Symbol
    max_iter::Int

    function IRFMatching(; horizon::Int=20, weighting::Symbol=:diagonal,
                         optimizer::Symbol=:lbfgs, max_iter::Int=500)
        horizon >= 1 || throw(ArgumentError("IRFMatching: horizon must be >= 1."))
        weighting in (:identity, :diagonal, :two_step, :optimal, :efficient) || throw(ArgumentError(
            "IRFMatching: weighting must be :identity, :diagonal, :two_step, :optimal, or :efficient."))
        new(horizon, weighting, optimizer, max_iter)
    end
end

"""
    SMM(; n_sim=5, T_sim=500, n_lags=2, burn=100, weighting=:two_step,
          optimizer=:nelder_mead, max_iter=500) <: AbstractEstimator

Simulated Method of Moments estimator for structural economies.

# Fields
- `n_sim::Int`: number of simulated paths averaged per objective evaluation (default `5`).
- `T_sim::Int`: length of each simulated time series (default `500`).
- `n_lags::Int`: number of autocovariance lags included in default moment targets (default `2`).
- `burn::Int`: burn-in periods used if stationary Lyapunov initialization is unavailable (default `100`).
- `weighting::Symbol`: GMM weighting strategy (`:identity`, `:diagonal`, `:two_step`, `:optimal`, or `:efficient`; default `:two_step`).
- `optimizer::Symbol`: numerical optimization algorithm (default `:nelder_mead`).
- `max_iter::Int`: maximum number of optimizer iterations (default `500`).
"""
struct SMM <: AbstractEstimator
    n_sim::Int
    T_sim::Int
    n_lags::Int
    burn::Int
    weighting::Symbol
    optimizer::Symbol
    max_iter::Int

    function SMM(; n_sim::Int=5, T_sim::Int=500, n_lags::Int=2, burn::Int=100,
                 weighting::Symbol=:two_step, optimizer::Symbol=:nelder_mead,
                 max_iter::Int=500)
        n_sim >= 1 || throw(ArgumentError("SMM: n_sim must be >= 1."))
        T_sim >= 10 || throw(ArgumentError("SMM: T_sim must be >= 10."))
        n_lags >= 0 || throw(ArgumentError("SMM: n_lags must be >= 0."))
        burn >= 0 || throw(ArgumentError("SMM: burn must be >= 0."))
        weighting in (:identity, :diagonal, :two_step, :optimal, :efficient) || throw(ArgumentError(
            "SMM: weighting must be :identity, :diagonal, :two_step, :optimal, or :efficient."))
        new(n_sim, T_sim, n_lags, burn, weighting, optimizer, max_iter)
    end
end

"""
    AnalyticalGMM(; n_lags=2, weighting=:identity, optimizer=:lbfgs,
                    max_iter=500) <: AbstractEstimator

Analytical autocovariance GMM estimator using exact Lyapunov moments with zero
simulation noise.

# Fields
- `n_lags::Int`: number of autocovariance lags included in the analytical moment vector (default `2`).
- `weighting::Symbol`: GMM weighting matrix choice (`:identity`, `:diagonal`, `:two_step`, `:optimal`, or `:efficient`; default `:identity`).
- `optimizer::Symbol`: numerical optimization algorithm (default `:lbfgs`).
- `max_iter::Int`: maximum number of optimizer iterations (default `500`).
"""
struct AnalyticalGMM <: AbstractEstimator
    n_lags::Int
    weighting::Symbol
    optimizer::Symbol
    max_iter::Int

    function AnalyticalGMM(; n_lags::Int=2, weighting::Symbol=:identity,
                           optimizer::Symbol=:lbfgs, max_iter::Int=500)
        n_lags >= 0 || throw(ArgumentError("AnalyticalGMM: n_lags must be >= 0."))
        weighting in (:identity, :diagonal, :two_step, :optimal, :efficient) || throw(ArgumentError(
            "AnalyticalGMM: weighting must be :identity, :diagonal, :two_step, :optimal, or :efficient."))
        new(n_lags, weighting, optimizer, max_iter)
    end
end

# =============================================================================
# Unified State-Space Adapter for ABCDSystem (completing Bug 7)
# =============================================================================

"""
    to_dsge_state_space(abcd::ABCDSystem{T}; d=nothing, H=nothing, Q=nothing) -> DSGEStateSpace{T}

Convert a canonical [`ABCDSystem`](@ref) (`x_{t+1} = A x_t + B ε_t`,
`y_t = C x_t + D ε_t`) into an exact [`DSGEStateSpace`](@ref), preserving
contemporaneous shock feed-through `D` via state augmentation when `!all(iszero, D)`.

# Keyword Arguments
- `d::Union{Nothing,AbstractVector{<:Real}}=nothing`: optional observation intercept vector (defaults to zeros).
- `H::Union{Nothing,AbstractMatrix{<:Real}}=nothing`: optional measurement-error covariance matrix (defaults to zeros).
- `Q::Union{Nothing,AbstractMatrix{<:Real}}=nothing`: optional structural shock covariance matrix (defaults to identity).
"""
function to_dsge_state_space(abcd::ABCDSystem{T};
                             d::Union{Nothing,AbstractVector{<:Real}}=nothing,
                             H::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                             Q::Union{Nothing,AbstractMatrix{<:Real}}=nothing) where {T<:AbstractFloat}
    n_obs = size(abcd.C, 1)
    n_x = size(abcd.A, 1)
    n_shk = size(abcd.B, 2)
    d_v = d === nothing ? zeros(T, n_obs) : Vector{T}(d)
    H_m = H === nothing ? zeros(T, n_obs, n_obs) : Matrix{T}(H)
    Q_m = Q === nothing ? Matrix{T}(I, n_shk, n_shk) : Matrix{T}(Q)
    if all(iszero, abcd.D)
        return DSGEStateSpace{T}(Matrix{T}(abcd.A), Matrix{T}(abcd.B),
                                 Matrix{T}(abcd.C), d_v, H_m, Q_m)
    end
    n_aug = n_x + n_shk
    G1_aug = zeros(T, n_aug, n_aug)
    G1_aug[1:n_x, 1:n_x] .= abcd.A
    G1_aug[1:n_x, (n_x + 1):n_aug] .= abcd.B
    B_aug = zeros(T, n_aug, n_shk)
    for j in 1:n_shk
        B_aug[n_x + j, j] = one(T)
    end
    Z_aug = hcat(Matrix{T}(abcd.C), Matrix{T}(abcd.D))
    return DSGEStateSpace{T}(G1_aug, B_aug, Z_aug, d_v, H_m, Q_m)
end

# =============================================================================
# Zero-Recompilation Economy Parameter Updater
# =============================================================================

"""
    _economy_with_params(econ::Economy, pdict::AbstractDict) -> Economy

Return a lightweight [`Economy`](@ref) with updated parameter values **without**
recompiling `TapeKernel` or mutating `econ`! Shares the compiled bytecode,
sparsity, and parameter partition when `econ` is a flat RA/RI economy.
"""
function _economy_with_params(econ::Economy, pdict::AbstractDict)
    if _economy_is_multi_block_dag(econ)
        # Update parameters on each block / top-level IR without mutating `econ`
        new_ir_params = ParameterDecl[
            haskey(pdict, p.name) && p.derived_expr === nothing ?
                ParameterDecl(p.name, Float64(pdict[p.name]); bounds=p.bounds,
                              derived_expr=p.derived_expr, role=p.role, description=p.description) : p
            for p in econ.ir.parameters
        ]
        new_blocks = AbstractBlock[_block_with_params(b, pdict) for b in econ.blocks]
        new_block_irs = BlockIR[b.ir for b in new_blocks if b isa EquationBlock]
        new_agent_irs = AgentBlockIR[b.ir for b in new_blocks if b isa AgentBlock]
        new_ir = EconomyIR(
            econ.ir.name;
            blocks=isempty(new_block_irs) ? econ.ir.blocks : new_block_irs,
            agents=isempty(new_agent_irs) ? econ.ir.agents : new_agent_irs,
            parameters=new_ir_params,
            variables=econ.ir.variables,
            shocks=econ.ir.shocks,
            shock_correlations=econ.ir.shock_correlations,
            information=econ.ir.information,
            constraints=econ.ir.constraints,
            steady_state_exprs=econ.ir.steady_state_exprs,
            calibrations=econ.ir.calibrations,
            metadata=econ.ir.metadata,
        )
        return Economy(econ.name, new_blocks, new_ir, nothing)
    end

    ce = _ensure_compiled(econ)
    θ_free = copy(ce.param_values[1:length(ce.partition.free_params)])
    for (i, pn) in enumerate(ce.partition.free_params)
        if haskey(pdict, pn)
            θ_free[i] = Float64(pdict[pn])
        end
    end
    θ_full = Float64.(_build_full_params(ce, θ_free))

    # Shallow copy of CompiledEconomy reusing exact TapeKernel, sparsity, & SS plan cache (ZERO recompilation!)
    ce_new = CompiledEconomy{TapeKernel}(
        ce.ir, ce.lowered_ir, ce.original_endog, ce.endog, ce.exog,
        ce.is_auxiliary, ce.scale, ce.forward_indices, ce.max_lag, ce.max_lead,
        ce.partition, ce.sparsity, θ_full, ce.param_index, ce.endog_index,
        ce.exog_index, ce.information, ce.expectation_aux, ce.kernel,
        ce.derived_kernel, ce.derived_target_indices, ce.ss_override_kernel,
        ce.ss_override_var_indices, ce.optimize, ce.foc_labels,
        ce.ss_plan_cache)
    return Economy(econ.name, econ.blocks, econ.ir, ce_new)
end

function _block_with_params(b::EquationBlock, pdict::AbstractDict)
    new_p = ParameterDecl[
        haskey(pdict, p.name) && p.derived_expr === nothing ?
            ParameterDecl(p.name, Float64(pdict[p.name]); bounds=p.bounds,
                          derived_expr=p.derived_expr, role=p.role, description=p.description) : p
        for p in b.ir.parameters
    ]
    new_ir = BlockIR(
        b.ir.name;
        inputs=b.ir.inputs,
        outputs=b.ir.outputs,
        parameters=new_p,
        variables=b.ir.variables,
        shocks=b.ir.shocks,
        information=b.ir.information,
        equations=b.ir.equations,
        constraints=b.ir.constraints,
        steady_state_exprs=b.ir.steady_state_exprs,
        calibrations=b.ir.calibrations,
        optimize=b.ir.optimize,
    )
    return EquationBlock(new_ir, b.kernel_cache)
end

function _block_with_params(b::DiscreteHAAgentBlock{T,I}, pdict::AbstractDict) where {T,I}
    np = copy(b.params)
    ip = b.individual
    new_beta = ip.beta
    new_u, new_up, new_upi = ip.utility, ip.utility_prime, ip.utility_prime_inv
    for (k, v) in pdict
        sym = Symbol(k)
        if haskey(np, sym)
            np[sym] = T(v)
        end
        if sym === :beta || sym === :beta_hh
            new_beta = T(v)
        elseif sym === :sigma && ip.utility isa CRRAUtility
            new_u, new_up, new_upi = _crra_utility(T(v))
        end
    end
    new_ip = IndividualProblem{T}(new_u, new_up, new_upi, new_beta,
                                  ip.budget_fn, copy(ip.borrowing_constraint),
                                  ip.adjustment_cost, ip.n_asset_dims; labor=ip.labor)
    return DiscreteHAAgentBlock{T,I}(b.name, b.inputs, b.outputs, new_ip,
                                     b.grid, b.income, np, b.model, b.distribution,
                                     b.information, b.dx)
end

_block_with_params(b::AbstractBlock, ::AbstractDict) = b

# =============================================================================
# EstimationProblem Container
# =============================================================================

"""
    EstimationProblem{T<:AbstractFloat, M, O<:ObservationModel, P, S}

Single unified empirical container binding a structural model (`Economy`,
`_CompiledSpec`, or `RationalInattentionProblem`), an [`ObservationModel`](@ref),
observed data (with automatic `TimeSeriesData` name matching and `NaN`
awareness), optional [`PriorSpec`](@ref), optional moment targets, prefilter
metadata, solver configuration, and static parameter partition
`(θ_ss | θ_dyn | θ_shock | θ_obs)`.

Swapping observables, measurement errors, or priors creates a new
`EstimationProblem` while reusing the exact same structural `Economy` object
with **zero mutation or recompilation**.

# Fields
- `model::M`: structural model (`Economy`, `_CompiledSpec`, or `RationalInattentionProblem`).
- `observation::O`: pure-data [`ObservationModel`](@ref) mapping model variables to data.
- `data::Matrix{T}`: oriented and prefiltered observation matrix (`n_obs × T_obs`).
- `raw_data::Any`: original unbound `TimeSeriesData` or `AbstractMatrix`.
- `dates::Any`: date vector extracted from `TimeSeriesData` (or `nothing`).
- `priors::P`: [`PriorSpec`](@ref) over estimated parameters (or `nothing` for MLE/GMM).
- `moments::Any`: optional custom moment function or target moment specification.
- `prefilter::Union{Nothing,PrefilterSpec{T}}`: prefilter inversion metadata (or `nothing`).
- `solver::S`: structural solver configuration (`Perturbation`, `SSJ`, `RationalInattention`, etc.).
- `theta0::Vector{T}`: initial parameter vector aligned with `param_names`.
- `param_names::Vector{Symbol}`: ordered estimated parameter names.
- `partition::NamedTuple`: static parameter index partition `(ss_idx, dyn_idx, shock_idx, obs_idx)`.
- `ri_param_builder::Any`: optional callable mapping extra parameters to a [`RationalInattentionProblem`](@ref).
- `ri_estimate_param::Symbol`: rational-inattention attention parameter being estimated (`:capacity` or `:omega`).
- `moments_vcov::Union{Nothing,Matrix{T}}`: optional empirical covariance matrix ``\\hat{\\Omega}`` of target moments for `IRFMatching`, `AnalyticalGMM`, or `SMM`.
"""
struct EstimationProblem{T<:AbstractFloat, M, O<:ObservationModel, P, S}
    model::M
    observation::O
    data::Matrix{T}                         # n_obs × T_obs (oriented & prefiltered)
    raw_data::Any                           # original TimeSeriesData or AbstractMatrix
    dates::Any                              # date vector when bound from TimeSeriesData
    priors::P                               # PriorSpec{T} or Nothing
    moments::Any                            # optional custom moment fn / target moments
    prefilter::Union{Nothing,PrefilterSpec{T}}
    solver::S                               # AbstractSolver (Perturbation, SSJ, RationalInattention, ...)
    theta0::Vector{T}                       # initial parameter vector in param_names order
    param_names::Vector{Symbol}             # ordered estimated parameter names
    partition::NamedTuple                   # (ss_idx, dyn_idx, shock_idx, obs_idx)
    ri_param_builder::Any                   # optional builder θ_extra -> RationalInattentionProblem
    ri_estimate_param::Symbol               # :capacity or :omega for RationalInattentionProblem
    moments_vcov::Union{Nothing,Matrix{T}}  # optional target-moment covariance Ω_hat
end

# Backward-compatible 14-argument constructor (omitting trailing moments_vcov)
function EstimationProblem{T,M,O,P,S}(
    model::M, observation::O, data::Matrix{T}, raw_data, dates,
    priors::P, moments, prefilter::Union{Nothing,PrefilterSpec{T}},
    solver::S, theta0::Vector{T}, param_names::Vector{Symbol},
    partition::NamedTuple, ri_param_builder, ri_estimate_param::Symbol
) where {T<:AbstractFloat, M, O<:ObservationModel, P, S}
    return EstimationProblem{T,M,O,P,S}(
        model, observation, data, raw_data, dates,
        priors, moments, prefilter, solver, theta0, param_names,
        partition, ri_param_builder, ri_estimate_param, nothing)
end

function _default_solver_for_model(model)
    if model isa Economy
        if _economy_has_agents(model)
            return SSJ()
        elseif _has_sticky_info_spec(model)
            return StickyInfo()
        elseif _has_ge_ri_spec(model) || _has_ri_spec(model)
            return RationalInattention()
        elseif _has_dispersed_info_spec(model)
            return DispersedInfo()
        else
            return Perturbation(; order=1)
        end
    elseif model isa RationalInattentionProblem
        return RationalInattention()
    elseif model isa _CompiledSpec
        return _spec_has_household(model) ? SSJ() : Perturbation(; order=1)
    end
    return Perturbation(; order=1)
end

function _default_param_value(model, obs::ObservationModel, pn::Symbol)
    obs_def = observation_param_defaults(obs)
    haskey(obs_def, pn) && return Float64(obs_def[pn])
    if model isa Economy
        if !_economy_is_multi_block_dag(model)
            ce = _ensure_compiled(model)
            idx = get(ce.param_index, pn, 0)
            idx > 0 && return Float64(ce.param_values[idx])
        else
            ap = _econ_all_params(model)
            haskey(ap, pn) && return Float64(ap[pn])
        end
    elseif model isa _CompiledSpec
        haskey(model.param_values, pn) && return Float64(model.param_values[pn])
        if _spec_has_household(model)
            hh = _hh(model)
            haskey(hh.het_params, pn) && return Float64(hh.het_params[pn])
            (pn === :beta || pn === :beta_hh) && return Float64(hh.individual.beta)
        end
    elseif model isa RationalInattentionProblem
        if pn === :kappa || pn === :capacity
            return model.capacity !== nothing ? Float64(model.capacity) : 1.0
        elseif pn === :omega
            return model.omega !== nothing ? Float64(model.omega) : 1.0
        elseif pn === :beta
            return Float64(model.beta)
        elseif pn === :rho && size(model.A, 1) >= 1
            return Float64(model.A[1, 1])
        elseif pn === :sigma && size(model.B, 1) >= 1
            return Float64(model.B[1, 1])
        end
    end
    return NaN
end

function _collect_sym_idents(se::SymExpr, out::Vector{Symbol}=Symbol[])
    if se.kind === :ident || se.kind === :param
        push!(out, se.val::Symbol)
    end
    for a in se.args
        _collect_sym_idents(a, out)
    end
    return out
end

function _compute_est_partition(model, obs::ObservationModel, param_names::Vector{Symbol})
    obs_p_set = Set{Symbol}(p.name for p in obs.params)
    # Also scan obs equations for any identifier not in model parameters
    ss_idx = Int[]
    dyn_idx = Int[]
    shock_idx = Int[]
    obs_idx = Int[]

    if model isa Economy && !_economy_is_multi_block_dag(model)
        ce = _ensure_compiled(model)
        ss_set = Set{Symbol}(ce.partition.ss)
        dyn_set = Set{Symbol}(ce.partition.dyn)
        shk_set = Set{Symbol}(ce.partition.shock)
        obs_ir_set = Set{Symbol}(ce.partition.obs)
        # Information channel parameters (capacity/cost/lambda/m) belong strictly to θ_dyn
        info_params = Set{Symbol}()
        for inf in ce.information
            for (_, se) in inf.param_bindings
                for sym in _collect_sym_idents(se)
                    push!(info_params, sym)
                end
            end
        end
        for (i, pn) in enumerate(param_names)
            if pn in obs_p_set || pn in obs_ir_set || !haskey(ce.param_index, pn)
                push!(obs_idx, i)
            elseif pn in info_params
                push!(dyn_idx, i)
            elseif pn in ss_set
                push!(ss_idx, i)
            elseif pn in shk_set
                push!(shock_idx, i)
            elseif pn in dyn_set
                push!(dyn_idx, i)
            else
                push!(dyn_idx, i)
            end
        end
    elseif model isa RationalInattentionProblem
        # RI steady state is always 0; all structural/RI params are θ_dyn, obs params are θ_obs
        for (i, pn) in enumerate(param_names)
            if pn in obs_p_set
                push!(obs_idx, i)
            else
                push!(dyn_idx, i)
            end
        end
    elseif model isa Economy && _economy_has_agents(model)
        # Multi-block HA Economy: partition into (θ_hh_ss, θ_agg_dyn, θ_obs) (#1067)
        agent_params = Set{Symbol}()
        for b in model.blocks
            if b isa AgentBlock
                for (k, _) in block_parameters(b)
                    push!(agent_params, Symbol(k))
                end
            end
        end
        for (i, pn) in enumerate(param_names)
            if pn in obs_p_set
                push!(obs_idx, i)
            elseif pn in agent_params || _ha_param_affects_hh_ss(pn)
                push!(ss_idx, i)
            else
                push!(dyn_idx, i)
            end
        end
    elseif model isa _CompiledSpec && _spec_has_household(model)
        # Single-spec HA _CompiledSpec: partition into (θ_hh_ss, θ_agg_dyn, θ_obs) (#1067)
        for (i, pn) in enumerate(param_names)
            if pn in obs_p_set
                push!(obs_idx, i)
            elseif _ha_param_affects_hh_ss(pn)
                push!(ss_idx, i)
            else
                push!(dyn_idx, i)
            end
        end
    else
        # Multi-block non-HA Economy or legacy RA _CompiledSpec
        for (i, pn) in enumerate(param_names)
            if pn in obs_p_set
                push!(obs_idx, i)
            else
                push!(ss_idx, i)
            end
        end
    end
    return (ss_idx=ss_idx, dyn_idx=dyn_idx, shock_idx=shock_idx, obs_idx=obs_idx)
end

"""
    EstimationProblem(model, obs, data;
                      priors=nothing, moments=nothing, prefilter=nothing,
                      hp_lambda=1600.0, solver=nothing, theta0=nothing,
                      param_names=nothing, measurement_error=nothing,
                      ri_param_builder=nothing, ri_estimate_param=:capacity) -> EstimationProblem

Construct a unified [`EstimationProblem`](@ref) without mutating or recompiling
`model`.

# Keyword Arguments
- `priors=nothing`: prior specification (`PriorSpec`, `DSGEPrior`, or `Dict`) for Bayesian estimation.
- `moments=nothing`: optional custom moment function or empirical moment targets for GMM/SMM/IRF matching.
- `moments_vcov::Union{Nothing,AbstractMatrix{<:Real}}=nothing`: optional empirical covariance matrix ``\\hat{\\Omega}`` of the target moments (`IRFMatching`, `AnalyticalGMM`, `SMM`).
- `prefilter::Union{Nothing,Symbol}=nothing`: data prefilter overriding `obs.prefilter` (`nothing` uses `obs.prefilter`).
- `hp_lambda::Real=1600.0`: Hodrick-Prescott smoothing parameter when `prefilter === :hp`.
- `solver=nothing`: structural solver (`nothing` selects a model-appropriate default).
- `theta0=nothing`: optional initial parameter vector (defaults to model/prior starting values).
- `param_names::Union{Nothing,AbstractVector{Symbol}}=nothing`: ordered estimated parameter names (`nothing` infers from `priors` or `model`).
- `measurement_error=nothing`: measurement-error specification when `obs` is passed as observable symbol(s).
- `ri_param_builder=nothing`: optional builder `theta_extra -> RationalInattentionProblem` for joint RI parameter estimation.
- `ri_estimate_param::Symbol=:capacity`: RI attention parameter updated during estimation (`:capacity` or `:omega`).
"""
function EstimationProblem(model, obs, data;
                           priors=nothing,
                           moments=nothing,
                           moments_vcov::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                           prefilter::Union{Nothing,Symbol}=nothing,
                           hp_lambda::Real=1600.0,
                           solver=nothing,
                           theta0=nothing,
                           param_names::Union{Nothing,AbstractVector{Symbol}}=nothing,
                           measurement_error=nothing,
                           ri_param_builder=nothing,
                           ri_estimate_param::Symbol=:capacity)
    obs_model = if obs isa ObservationModel
        obs
    elseif obs isa AbstractVector{Symbol}
        ObservationModel(obs; measurement_error=measurement_error,
                         prefilter=(prefilter === nothing ? :none : prefilter),
                         hp_lambda=hp_lambda)
    elseif obs isa Symbol
        ObservationModel(Symbol[obs]; measurement_error=measurement_error,
                         prefilter=(prefilter === nothing ? :none : prefilter),
                         hp_lambda=hp_lambda)
    else
        throw(ArgumentError(
            "EstimationProblem: `obs` must be an ObservationModel or Vector{Symbol}, got $(typeof(obs))."))
    end

    pf_eff = prefilter === nothing ? obs_model.prefilter : prefilter
    bound = bind_data(obs_model, data; prefilter=pf_eff, hp_lambda=hp_lambda)

    prior_spec = if priors === nothing
        nothing
    elseif priors isa PriorSpec
        priors
    elseif priors isa DSGEPrior
        PriorSpec(priors)
    elseif priors isa AbstractDict
        PriorSpec(Dict{Symbol,Distribution}(Symbol(k) => v for (k, v) in priors))
    else
        throw(ArgumentError(
            "EstimationProblem: `priors` must be PriorSpec, DSGEPrior, Dict, or nothing, got $(typeof(priors))."))
    end

    pnames = if param_names !== nothing
        Symbol[param_names...]
    elseif prior_spec !== nothing
        copy(prior_spec.param_names)
    elseif theta0 isa AbstractDict || theta0 isa NamedTuple
        sort(Symbol[Symbol(k) for k in keys(theta0)])
    elseif model isa RationalInattentionProblem
        Symbol[ri_estimate_param === :omega ? :omega : :kappa]
    else
        throw(ArgumentError(
            "EstimationProblem: provide `priors`, `param_names`, or a Dict/NamedTuple `theta0` to specify estimated parameters."))
    end

    # Ensure prior_spec ordering matches pnames
    if prior_spec !== nothing && prior_spec.param_names != pnames
        Set(prior_spec.param_names) == Set(pnames) || throw(ArgumentError(
            "EstimationProblem: param_names ($pnames) do not match prior names ($(prior_spec.param_names))."))
        pnames = copy(prior_spec.param_names)
    end

    n_p = length(pnames)
    th0 = Vector{Float64}(undef, n_p)
    if theta0 === nothing
        pmu = prior_spec === nothing ? fill(NaN, n_p) : prior_mean(prior_spec)
        for (i, pn) in enumerate(pnames)
            v = _default_param_value(model, obs_model, pn)
            if isfinite(v)
                th0[i] = v
            elseif isfinite(pmu[i])
                th0[i] = pmu[i]
            else
                th0[i] = 0.5
            end
        end
    elseif theta0 isa AbstractDict
        for (i, pn) in enumerate(pnames)
            haskey(theta0, pn) || throw(ArgumentError(
                "EstimationProblem: theta0 missing parameter :$pn."))
            th0[i] = Float64(theta0[pn])
        end
    elseif theta0 isa NamedTuple
        for (i, pn) in enumerate(pnames)
            hasproperty(theta0, pn) || throw(ArgumentError(
                "EstimationProblem: theta0 missing parameter :$pn."))
            th0[i] = Float64(getproperty(theta0, pn))
        end
    elseif theta0 isa AbstractVector
        length(theta0) == n_p || throw(DimensionMismatch(
            "EstimationProblem: theta0 length ($(length(theta0))) must match param_names ($n_p)."))
        th0 .= Float64.(theta0)
    else
        throw(ArgumentError("EstimationProblem: unsupported theta0 type $(typeof(theta0))."))
    end

    slv = solver === nothing ? _default_solver_for_model(model) : solver
    part = _compute_est_partition(model, obs_model, pnames)
    mvcov = if moments_vcov === nothing
        nothing
    else
        M = Matrix{Float64}(moments_vcov)
        size(M, 1) == size(M, 2) && size(M, 1) >= 1 || throw(DimensionMismatch(
            "EstimationProblem: moments_vcov must be a non-empty square matrix, got $(size(M))."))
        all(isfinite, M) || throw(ArgumentError(
            "EstimationProblem: moments_vcov must contain only finite entries."))
        Matrix{Float64}(0.5 .* (M .+ M'))
    end

    return EstimationProblem{Float64,typeof(model),typeof(obs_model),typeof(prior_spec),typeof(slv)}(
        model, obs_model, bound.data, data, bound.dates,
        prior_spec, moments, bound.prefilter, slv, th0, pnames, part,
        ri_param_builder, ri_estimate_param, mvcov)
end

function Base.show(io::IO, prob::EstimationProblem{T}) where {T}
    print(io, "EstimationProblem{$T}(model=", typeof(prob.model).name.name,
          ", obs=[", join(string.(prob.observation.obs_names), ", "), "]",
          ", T=", size(prob.data, 2),
          ", params=[", join(string.(prob.param_names), ", "), "]",
          ", solver=", typeof(prob.solver).name.name, ")")
end

# =============================================================================
# Exact AD Linearized Solution for Flat RA Economy (Implicit Differentiation!)
# =============================================================================

struct _SylvesterGeneralFactors
    P_fact::LU{Float64,Matrix{Float64},Vector{Int}}
    TA::Matrix{Float64}
    UA::Matrix{Float64}
    blocks_A::Vector{Tuple{Int,Int}}
    TB::Matrix{Float64}
    UB::Matrix{Float64}
    blocks_B::Vector{Tuple{Int,Int}}
    A::Matrix{Float64}
    G1::Matrix{Float64}
end

"""
    _sylvester_general_factors(P, F_lead, G1; P_fact=nothing) -> _SylvesterGeneralFactors

Pre-factor `P` (LU) and compute real Schur decompositions of `A = P \\ F_lead`
and `G1` ONCE so multiple right-hand sides `P * X + F_lead * X * G1 = R_k`
(across all `N` parameter partials in `_economy_ad_base_ss`) reuse the exact
same factorizations (`#1066`).
"""
function _sylvester_general_factors(P::Matrix{Float64}, F_lead::Matrix{Float64},
                                    G1::Matrix{Float64};
                                    P_fact=nothing)
    Pf = P_fact === nothing ? lu(P) : P_fact
    A = Pf \ F_lead
    SA = schur(A)
    SB = schur(G1)
    TA = Matrix{Float64}(SA.T)
    UA = Matrix{Float64}(SA.Z)
    TB = Matrix{Float64}(SB.T)
    UB = Matrix{Float64}(SB.Z)
    return _SylvesterGeneralFactors(
        Pf, TA, UA, _schur_blocks(TA), TB, UB, _schur_blocks(TB), A, G1)
end

"""
    _solve_sylvester_real_schur!(Y, TA, blocks_A, TB, blocks_B, CS, W_q, R_q, M4, b4; pivot_tol=1e-12) -> Bool

Solve `Y + TA * Y * TB = CS` in-place for real quasi-upper-triangular `TA` and `TB`
via real Bartels-Stewart back-substitution (`O(n^3)`). Returns `false` if any
1×1, 2×2, or 4×4 diagonal block is near-singular.
"""
function _solve_sylvester_real_schur!(
    Y::Matrix{Float64},
    TA::Matrix{Float64},
    blocks_A::Vector{Tuple{Int,Int}},
    TB::Matrix{Float64},
    blocks_B::Vector{Tuple{Int,Int}},
    CS::Matrix{Float64},
    W_q::Matrix{Float64},
    R_q::Matrix{Float64},
    M4::Matrix{Float64},
    b4::Vector{Float64};
    pivot_tol::Float64=1e-12,
)
    n = size(TA, 1)
    mA = length(blocks_A)
    mB = length(blocks_B)
    fill!(Y, 0.0)

    @inbounds for q in 1:mB
        jq, sq = blocks_B[q]
        q_end = jq + sq - 1

        # R_q = CS[:, jq:q_end] - TA * (Y[:, 1:(jq-1)] * TB[1:(jq-1), jq:q_end])
        if jq > 1
            Wq_v = @view W_q[:, 1:sq]
            Rq_v = @view R_q[:, 1:sq]
            mul!(Wq_v, @view(Y[:, 1:(jq - 1)]), @view(TB[1:(jq - 1), jq:q_end]))
            mul!(Rq_v, TA, Wq_v)
            for b in 1:sq, i in 1:n
                R_q[i, b] = CS[i, jq + b - 1] - R_q[i, b]
            end
        else
            for b in 1:sq, i in 1:n
                R_q[i, b] = CS[i, jq + b - 1]
            end
        end

        for p in mA:-1:1
            ip, sp = blocks_A[p]
            p_end = ip + sp - 1

            # Y_blk + A_pp * Y_blk * B_qq = R_q[ip:p_end, 1:sq] - (TA[ip:p_end, (p_end+1):n] * Y[(p_end+1):n, jq:q_end]) * B_qq
            if sp == 1 && sq == 1
                r11 = R_q[ip, 1]
                b11 = TB[jq, jq]
                if p_end < n
                    acc = 0.0
                    for k in (p_end + 1):n
                        acc += TA[ip, k] * Y[k, jq]
                    end
                    r11 -= acc * b11
                end
                denom = 1.0 + TA[ip, ip] * b11
                abs(denom) <= pivot_tol && return false
                Y[ip, jq] = r11 / denom

            elseif sp == 2 && sq == 1
                r1 = R_q[ip, 1]
                r2 = R_q[ip + 1, 1]
                b11 = TB[jq, jq]
                if p_end < n
                    t1 = 0.0; t2 = 0.0
                    for k in (p_end + 1):n
                        yk = Y[k, jq]
                        t1 += TA[ip, k] * yk
                        t2 += TA[ip + 1, k] * yk
                    end
                    r1 -= t1 * b11
                    r2 -= t2 * b11
                end
                m11 = 1.0 + b11 * TA[ip, ip]
                m12 = b11 * TA[ip, ip + 1]
                m21 = b11 * TA[ip + 1, ip]
                m22 = 1.0 + b11 * TA[ip + 1, ip + 1]
                det2 = m11 * m22 - m12 * m21
                abs(det2) <= pivot_tol && return false
                inv_d = 1.0 / det2
                Y[ip, jq] = (m22 * r1 - m12 * r2) * inv_d
                Y[ip + 1, jq] = (-m21 * r1 + m11 * r2) * inv_d

            elseif sp == 1 && sq == 2
                r1 = R_q[ip, 1]
                r2 = R_q[ip, 2]
                b11 = TB[jq, jq];     b12 = TB[jq, jq + 1]
                b21 = TB[jq + 1, jq]; b22 = TB[jq + 1, jq + 1]
                if p_end < n
                    t1 = 0.0; t2 = 0.0
                    for k in (p_end + 1):n
                        ak = TA[ip, k]
                        t1 += ak * Y[k, jq]
                        t2 += ak * Y[k, jq + 1]
                    end
                    r1 -= t1 * b11 + t2 * b21
                    r2 -= t1 * b12 + t2 * b22
                end
                a11 = TA[ip, ip]
                # (I_2 + a11 * B_qq') * [y1; y2] = [r1; r2]
                m11 = 1.0 + a11 * b11
                m12 = a11 * b21
                m21 = a11 * b12
                m22 = 1.0 + a11 * b22
                det2 = m11 * m22 - m12 * m21
                abs(det2) <= pivot_tol && return false
                inv_d = 1.0 / det2
                Y[ip, jq] = (m22 * r1 - m12 * r2) * inv_d
                Y[ip, jq + 1] = (-m21 * r1 + m11 * r2) * inv_d

            else # sp == 2 && sq == 2
                r11 = R_q[ip, 1];     r12 = R_q[ip, 2]
                r21 = R_q[ip + 1, 1]; r22 = R_q[ip + 1, 2]
                b11 = TB[jq, jq];     b12 = TB[jq, jq + 1]
                b21 = TB[jq + 1, jq]; b22 = TB[jq + 1, jq + 1]
                if p_end < n
                    t11 = 0.0; t12 = 0.0; t21 = 0.0; t22 = 0.0
                    for k in (p_end + 1):n
                        a1k = TA[ip, k]; a2k = TA[ip + 1, k]
                        yk1 = Y[k, jq];  yk2 = Y[k, jq + 1]
                        t11 += a1k * yk1; t12 += a1k * yk2
                        t21 += a2k * yk1; t22 += a2k * yk2
                    end
                    r11 -= t11 * b11 + t12 * b21
                    r12 -= t11 * b12 + t12 * b22
                    r21 -= t21 * b11 + t22 * b21
                    r22 -= t21 * b12 + t22 * b22
                end
                a11 = TA[ip, ip];     a12 = TA[ip, ip + 1]
                a21 = TA[ip + 1, ip]; a22 = TA[ip + 1, ip + 1]
                # I_4 + kron(B_qq', A_pp)
                M4[1, 1] = 1.0 + b11 * a11; M4[1, 2] = b11 * a12;       M4[1, 3] = b21 * a11;       M4[1, 4] = b21 * a12
                M4[2, 1] = b11 * a21;       M4[2, 2] = 1.0 + b11 * a22; M4[2, 3] = b21 * a21;       M4[2, 4] = b21 * a22
                M4[3, 1] = b12 * a11;       M4[3, 2] = b12 * a12;       M4[3, 3] = 1.0 + b22 * a11; M4[3, 4] = b22 * a12
                M4[4, 1] = b12 * a21;       M4[4, 2] = b12 * a22;       M4[4, 3] = b22 * a21;       M4[4, 4] = 1.0 + b22 * a22
                b4[1] = r11; b4[2] = r21; b4[3] = r12; b4[4] = r22
                F4 = lu!(M4; check=false)
                issuccess(F4) || return false
                for d_i in 1:4
                    abs(F4.factors[d_i, d_i]) <= pivot_tol && return false
                end
                ldiv!(F4, b4)
                Y[ip, jq] = b4[1];     Y[ip + 1, jq] = b4[2]
                Y[ip, jq + 1] = b4[3]; Y[ip + 1, jq + 1] = b4[4]
            end
        end
    end
    return true
end

function _solve_sylvester_general_factored(
    fac::_SylvesterGeneralFactors,
    R::Matrix{Float64};
    Y_buf::Matrix{Float64}=Matrix{Float64}(undef, size(R, 1), size(R, 2)),
    CS_buf::Matrix{Float64}=Matrix{Float64}(undef, size(R, 1), size(R, 2)),
    Tmp_buf::Matrix{Float64}=Matrix{Float64}(undef, size(R, 1), size(R, 2)),
    W_q::Matrix{Float64}=Matrix{Float64}(undef, size(R, 1), 2),
    R_q::Matrix{Float64}=Matrix{Float64}(undef, size(R, 1), 2),
    M4::Matrix{Float64}=Matrix{Float64}(undef, 4, 4),
    b4::Vector{Float64}=Vector{Float64}(undef, 4),
)
    C = fac.P_fact \ R
    mul!(Tmp_buf, fac.UA', C)
    mul!(CS_buf, Tmp_buf, fac.UB)
    ok = _solve_sylvester_real_schur!(
        Y_buf, fac.TA, fac.blocks_A, fac.TB, fac.blocks_B, CS_buf, W_q, R_q, M4, b4)
    if ok
        mul!(Tmp_buf, fac.UA, Y_buf)
        X = Tmp_buf * fac.UB'
        all(isfinite, X) && return X
    end
    # Rare fallback when a real Schur diagonal block is near-singular: complex Schur
    n = size(R, 1)
    SA = schur(ComplexF64.(fac.A))
    SB = schur(ComplexF64.(fac.G1))
    TAc, UAc = SA.T, SA.Z
    TBc, UBc = SB.T, SB.Z
    RHS = UAc' * ComplexF64.(C) * UBc
    Yc = zeros(ComplexF64, n, n)
    rhs_col = Vector{ComplexF64}(undef, n)
    In = Matrix{ComplexF64}(I, n, n)
    for j in 1:n
        copyto!(rhs_col, view(RHS, :, j))
        for k in 1:(j - 1)
            bkj = TBc[k, j]
            iszero(bkj) && continue
            rhs_col .-= bkj .* (TAc * view(Yc, :, k))
        end
        Yc[:, j] = UpperTriangular(In + TBc[j, j] * TAc) \ rhs_col
    end
    return real.(UAc * Yc * UBc')
end

"""
    _solve_sylvester_general(P, F_lead, G1, R) -> dG1

Solve the linear matrix equation `P * X + F_lead * X * G1 = R` for `X = dG1`
(the exact Fréchet derivative of the first-order RE transition matrix `G1`
satisfying `(F_lead * G1 + F_cur) * G1 + F_lag = 0`) using real-Schur
Bartels-Stewart back-substitution (`O(n^3)`; `#1066`).
"""
function _solve_sylvester_general(P::Matrix{Float64}, F_lead::Matrix{Float64},
                                  G1::Matrix{Float64}, R::Matrix{Float64})
    fac = _sylvester_general_factors(P, F_lead, G1)
    return _solve_sylvester_general_factored(fac, R)
end

"""
    _economy_ad_base_ss(econ::Economy, param_names, theta_dual;
                        y_ss_primal=nothing, G1_primal=nothing, impact_primal=nothing)
        -> NamedTuple

Compute exact `ForwardDiff.Dual` `(G1, impact, ss_vec)` for a flat first-order
RA [`Economy`](@ref) via implicit differentiation of its compiled
[`TapeKernel`](@ref):
1. Steady state: `(J_lead + J_cur + J_lag) dy* = -J_θ dθ`
2. Policy transition: `(J_lead G1 + J_cur) dG1 + J_lead dG1 G1 = -(dJ_lead G1^2 + dJ_cur G1 + dJ_lag)`
3. Shock impact (incorporating `L_ε(θ_shock)`):
   `P dM_unit = -(dJ_shk + (dJ_lead G1 + J_lead dG1 + dJ_cur) M_unit)`,
   `impact(θ) = M_unit(θ) * L_ε(θ)`.
Zero finite-difference noise, zero `schur(::Matrix{Dual})` failures!
"""
function _economy_ad_base_ss(econ::Economy, param_names::Vector{Symbol},
                             theta_dual::AbstractVector{D};
                             cached_ss=nothing,
                             cached_sol=nothing) where {D<:ForwardDiff.Dual}
    ce = _ensure_compiled(econ)
    T = ForwardDiff.valtype(D)
    Tag = ForwardDiff.tagtype(D)
    N = ForwardDiff.npartials(D)

    # Extract primal parameter values and build primal Economy
    theta_val = Float64[Float64(ForwardDiff.value(x)) for x in theta_dual]
    pdict_val = Dict{Symbol,Float64}(param_names[i] => theta_val[i] for i in eachindex(param_names))
    econ_val = _economy_with_params(econ, pdict_val)
    ce_val = _ensure_compiled(econ_val)

    ss_obj = cached_ss !== nothing ? cached_ss : steady_state(econ_val)
    sol_obj = cached_sol !== nothing ? cached_sol : solve(econ_val, Perturbation(; order=1); ss=ss_obj)
    (sol_obj isa DSGESolution && is_determined(sol_obj)) || return nothing

    ny = length(ce_val.endog)
    ne = length(ce_val.exog)
    nfree = length(ce_val.partition.free_params)
    y_ss0 = Float64.(ss_obj.values)
    G1_0 = Matrix{Float64}(sol_obj.G1)
    ε0 = zeros(Float64, ne)

    # Build Dual free-parameter vector θ_free(theta_dual) and derived full vector θ_full(theta_dual)
    θ_free_d = D[D(ce_val.param_values[i]) for i in 1:nfree]
    free_idx = Dict{Symbol,Int}(pn => i for (i, pn) in enumerate(ce_val.partition.free_params))
    for (k, pn) in enumerate(param_names)
        fi = get(free_idx, pn, 0)
        fi > 0 && (θ_free_d[fi] = theta_dual[k])
    end
    θ_full_d = _build_full_params(ce_val, θ_free_d)
    θ_free_0 = Float64[Float64(ForwardDiff.value(x)) for x in θ_free_d]

    # Step 1: Exact Dual steady state dy* via IFT on TapeKernel
    # F_ss(y, θ) = residual(k, y, y, y, 0, θ) = 0
    jacs0 = kernel_jacobians(ce_val, y_ss0, ε0, θ_free_0)
    J_cur0 = Matrix{Float64}(jacs0.J_cur)
    J_lag0 = Matrix{Float64}(jacs0.J_lag)
    J_lead0 = Matrix{Float64}(jacs0.J_lead)
    J_shk0 = Matrix{Float64}(jacs0.J_shock)
    J_ss0 = J_cur0 + J_lag0 + J_lead0

    # Evaluate F_ss(y_ss0, θ_full_d) in a single Dual pass!
    F_ss_d = Vector{D}(undef, ny)
    residual!(F_ss_d, ce_val.kernel, D.(y_ss0), D.(y_ss0), D.(y_ss0), D.(ε0), θ_full_d)
    J_ss_fact = lu(J_ss0; check=false)
    issuccess(J_ss_fact) || return nothing
    dy_cols = Matrix{Float64}(undef, ny, N)
    for k in 1:N
        dF_k = Float64[Float64(ForwardDiff.partials(F_ss_d[i], k)) for i in 1:ny]
        dy_cols[:, k] = -(J_ss_fact \ dF_k)
    end
    y_ss_d = Vector{D}(undef, ny)
    @inbounds for i in 1:ny
        pt = ForwardDiff.Partials{N,T}(ntuple(k -> T(dy_cols[i, k]), Val(N)))
        y_ss_d[i] = ForwardDiff.Dual{Tag}(T(y_ss0[i]), pt)
    end

    # Step 2: Exact directional derivatives (dJ_cur, dJ_lag, dJ_lead, dJ_shk) along each partial k
    # Sparse-colored nested ForwardDiff on z = [y_t; y_lag; y_lead; ε] using ce_val.sparsity
    # evaluates only n_colors passes instead of 3*ny + ne dense columns (#1066).
    J_cur_d = zeros(D, ny, ny)
    J_lag_d = zeros(D, ny, ny)
    J_lead_d = zeros(D, ny, ny)
    J_shk_d = zeros(D, ny, ne)
    sp = ce_val.sparsity
    if sp !== nothing
        S_cur = sp.S_cur
        S_lag = sp.S_lag
        S_lead = sp.S_lead
        S_shk = sp.S_shock
        S_all = hcat(S_cur, S_lag, S_lead, S_shk)
        colors, n_colors = _greedy_column_coloring(S_all)
        if n_colors > 0
            c_cur = view(colors, 1:ny)
            c_lag = view(colors, (ny + 1):(2 * ny))
            c_lead = view(colors, (2 * ny + 1):(3 * ny))
            c_shk = view(colors, (3 * ny + 1):(3 * ny + ne))
            kernel_val = ce_val.kernel
            function _res_colored_dual(t_vec)
                R_el = promote_type(eltype(t_vec), D)
                yc = Vector{R_el}(undef, ny)
                yl = Vector{R_el}(undef, ny)
                yld = Vector{R_el}(undef, ny)
                ev = Vector{R_el}(undef, ne)
                @inbounds for j in 1:ny
                    yj = R_el(y_ss_d[j])
                    cc = c_cur[j];  yc[j] = cc == 0 ? yj : yj + t_vec[cc]
                    cl = c_lag[j];  yl[j] = cl == 0 ? yj : yj + t_vec[cl]
                    cf = c_lead[j]; yld[j] = cf == 0 ? yj : yj + t_vec[cf]
                end
                @inbounds for j in 1:ne
                    cs = c_shk[j]
                    ev[j] = cs == 0 ? zero(R_el) : R_el(t_vec[cs])
                end
                out = Vector{R_el}(undef, ny)
                residual!(out, kernel_val, yc, yl, yld, ev, θ_full_d)
                return out
            end
            J_comp_d = ForwardDiff.jacobian(_res_colored_dual, zeros(D, n_colors))
            @inbounds for j in 1:ny
                cc = c_cur[j]
                if cc > 0
                    for i in 1:ny
                        S_cur[i, j] && (J_cur_d[i, j] = J_comp_d[i, cc])
                    end
                end
                cl = c_lag[j]
                if cl > 0
                    for i in 1:ny
                        S_lag[i, j] && (J_lag_d[i, j] = J_comp_d[i, cl])
                    end
                end
                cf = c_lead[j]
                if cf > 0
                    for i in 1:ny
                        S_lead[i, j] && (J_lead_d[i, j] = J_comp_d[i, cf])
                    end
                end
            end
            @inbounds for j in 1:ne
                cs = c_shk[j]
                if cs > 0
                    for i in 1:ny
                        S_shk[i, j] && (J_shk_d[i, j] = J_comp_d[i, cs])
                    end
                end
            end
        end
    else
        z0_d = vcat(y_ss_d, y_ss_d, y_ss_d, zeros(D, ne))
        function _res_z_dual(z)
            yt = @view z[1:ny]
            yl = @view z[(ny + 1):(2 * ny)]
            yld = @view z[(2 * ny + 1):(3 * ny)]
            ev = @view z[(3 * ny + 1):(3 * ny + ne)]
            R_el = promote_type(eltype(z), D)
            out = Vector{R_el}(undef, ny)
            residual!(out, ce_val.kernel, yt, yl, yld, ev, θ_full_d)
            return out
        end
        J_all_d = ForwardDiff.jacobian(_res_z_dual, z0_d)
        J_cur_d = J_all_d[:, 1:ny]
        J_lag_d = J_all_d[:, (ny + 1):(2 * ny)]
        J_lead_d = J_all_d[:, (2 * ny + 1):(3 * ny)]
        J_shk_d = J_all_d[:, (3 * ny + 1):(3 * ny + ne)]
    end

    # Step 3: Implicit differentiation of (J_lead * G1 + J_cur) * G1 + J_lag = 0
    # Factor P0, A = P0 \ J_lead0 (real Schur), and G1_0 (real Schur) ONCE for all N partials (#1066).
    P0 = J_lead0 * G1_0 + J_cur0
    P0_fact = lu(P0; check=false)
    issuccess(P0_fact) || return nothing
    M_unit0 = -(P0_fact \ J_shk0)
    G1_sq = G1_0 * G1_0
    sylv_fac = _sylvester_general_factors(P0, J_lead0, G1_0; P_fact=P0_fact)
    Y_buf = Matrix{Float64}(undef, ny, ny)
    CS_buf = Matrix{Float64}(undef, ny, ny)
    Tmp_buf = Matrix{Float64}(undef, ny, ny)
    W_q = Matrix{Float64}(undef, ny, 2)
    R_q = Matrix{Float64}(undef, ny, 2)
    M4 = Matrix{Float64}(undef, 4, 4)
    b4 = Vector{Float64}(undef, 4)

    dG1_list = Vector{Matrix{Float64}}(undef, N)
    dM_unit_list = Vector{Matrix{Float64}}(undef, N)
    for k in 1:N
        dJc = Float64.(ForwardDiff.partials.(J_cur_d, k))
        dJl = Float64.(ForwardDiff.partials.(J_lag_d, k))
        dJld = Float64.(ForwardDiff.partials.(J_lead_d, k))
        dJs = Float64.(ForwardDiff.partials.(J_shk_d, k))

        rhs_G = -(dJld * G1_sq + dJc * G1_0 + dJl)
        dG1_k = _solve_sylvester_general_factored(
            sylv_fac, rhs_G;
            Y_buf=Y_buf, CS_buf=CS_buf, Tmp_buf=Tmp_buf,
            W_q=W_q, R_q=R_q, M4=M4, b4=b4)
        dG1_list[k] = dG1_k

        rhs_M = -(dJs + (dJld * G1_0 + J_lead0 * dG1_k + dJc) * M_unit0)
        dM_unit_list[k] = P0_fact \ rhs_M
    end

    G1_d = Matrix{D}(undef, ny, ny)
    M_unit_d = Matrix{D}(undef, ny, ne)
    @inbounds for j in 1:ny, i in 1:ny
        pt = ForwardDiff.Partials{N,T}(ntuple(k -> T(dG1_list[k][i, j]), Val(N)))
        G1_d[i, j] = ForwardDiff.Dual{Tag}(T(G1_0[i, j]), pt)
    end
    @inbounds for j in 1:ne, i in 1:ny
        pt = ForwardDiff.Partials{N,T}(ntuple(k -> T(dM_unit_list[k][i, j]), Val(N)))
        M_unit_d[i, j] = ForwardDiff.Dual{Tag}(T(M_unit0[i, j]), pt)
    end

    # Step 4: Dual shock covariance L_ε(θ_shock) -> impact_d = M_unit_d * L_ε_d
    shocks = ce_val.lowered_ir.blocks[1].shocks
    stds_d = Vector{D}(undef, ne)
    for j in 1:ne
        sh = shocks[j]
        stds_d[j] = sh.std_param === nothing ? D(sh.std) : θ_full_d[ce_val.param_index[sh.std_param]]
    end
    if isempty(ce_val.lowered_ir.shock_correlations)
        impact_d = M_unit_d * Diagonal(stds_d)
    else
        # Full Dual Cholesky of correlated shock covariance Σ_ε(θ)
        Sig_d = Matrix{D}(Diagonal(stds_d .^ 2))
        for (s1, s2, val) in ce_val.lowered_ir.shock_correlations
            i1 = ce_val.exog_index[s1]
            i2 = ce_val.exog_index[s2]
            rho_d = val isa SymExpr ? _eval_obs_scalar(val, Dict{Symbol,D}(
                ce_val.partition.all_params[i] => θ_full_d[i] for i in eachindex(θ_full_d))) : D(val)
            c12 = rho_d * stds_d[i1] * stds_d[i2]
            Sig_d[i1, i2] = c12
            Sig_d[i2, i1] = c12
        end
        L_d = Matrix{D}(cholesky(Symmetric(Sig_d)).L)
        impact_d = M_unit_d * L_d
    end

    return (G1=G1_d, impact=impact_d, C_map=Matrix{D}(I, ny, ny),
            D_map=zeros(D, ny, ne), Q=Matrix{D}(I, ne, ne),
            var_syms=Symbol[ce_val.endog...], ss_vec=y_ss_d,
            is_ri=false, ri_nx=0, ri_A=nothing)
end

# Base state-space extractors & solver helpers for SSJEconomySolution / _CompiledSpec
function _ssj_econ_base_ss_info(sol::SSJEconomySolution{T}) where {T<:AbstractFloat}
    var_syms = Symbol.(sol.variables)
    ss_vec = T[get(sol.steady_state.aggregates, nm, get(sol.steady_state.prices, nm, zero(T)))
               for nm in var_syms]
    n_shk = size(sol.impact, 2)
    return (G1=sol.G1, impact=sol.impact, C_map=sol.C_obs, D_map=sol.D_obs,
            Q=Matrix{T}(I, n_shk, n_shk), var_syms=var_syms,
            ss_vec=ss_vec, is_ri=false, ri_nx=0, ri_A=nothing)
end

@inline function _obs_sol_arg(sol)
    return sol isa SSJEconomySolution ? _ssj_econ_base_ss_info(sol) : sol
end

function _solve_compiled_spec_with_solver(ns::_CompiledSpec, solver; threaded::Bool=true)
    if solver isa Perturbation
        return solver.order == 1 ? solve(ns; method=solver.method, silent=true) :
               solve(ns; method=:perturbation, order=solver.order)
    elseif solver isa Projection
        return solve(ns; method=:projection, degree=solver.degree,
                     max_iter=solver.max_iter, tol=solver.tol, threaded=threaded)
    elseif solver isa PFI
        return solve(ns; method=:pfi, degree=solver.degree, damping=solver.damping,
                     max_iter=solver.max_iter, tol=solver.tol, threaded=threaded)
    elseif solver isa VFI
        return solve(ns; method=:vfi, max_iter=solver.max_iter, tol=solver.tol,
                     howard_steps=solver.howard_steps)
    end
    return solve(ns; method=:gensys, silent=true)
end

function _prior_spec_to_base_dsge_prior(ps::PriorSpec{T}) where {T<:AbstractFloat}
    isempty(ps.joints) && return to_dsge_prior(ps)
    n = length(ps.param_names)
    dists = Vector{Distribution}(undef, n)
    for i in 1:n
        if ps.marginals[i] !== nothing
            dists[i] = ps.marginals[i]
        end
    end
    for (jb, jp) in enumerate(ps.joints)
        inds = ps.joint_indices[jb]
        mu_j = try
            mean(jp.dist)
        catch e
            (e isa MethodError || e isa DomainError) || rethrow(e)
            zeros(Float64, length(inds))
        end
        sd_j = try
            sqrt.(max.(diag(cov(jp.dist)), 1e-4))
        catch e
            (e isa MethodError || e isa DomainError) || rethrow(e)
            ones(Float64, length(inds))
        end
        for (k, idx) in enumerate(inds)
            m_k = isfinite(mu_j[k]) ? Float64(mu_j[k]) : 0.0
            s_k = isfinite(sd_j[k]) && sd_j[k] > 0.0 ? Float64(sd_j[k]) : 1.0
            dists[idx] = _apply_truncation(Normal(m_k, s_k), Float64(ps.lower[idx]), Float64(ps.upper[idx]))
        end
    end
    return DSGEPrior{T}(copy(ps.param_names), dists, copy(ps.lower), copy(ps.upper))
end

# =============================================================================
# Partitioned High-Performance Likelihood Evaluator
# =============================================================================

mutable struct _PartitionCache
    last_ss_key::Union{Nothing,Vector{Float64}}
    last_ss::Any
    last_dyn_key::Union{Nothing,Vector{Float64}}
    last_sol::Any
    last_unit_impact::Union{Nothing,Matrix{Float64}}
    last_block_jacs::Union{Nothing,Dict{Symbol,Any}}
end
_PartitionCache() = _PartitionCache(nothing, nothing, nothing, nothing, nothing, nothing)
_PartitionCache(a, b, c, d, e) = _PartitionCache(a, b, c, d, e, nothing)

"""
    PartitionedLikelihood{P<:EstimationProblem}
    PartitionedLikelihood(prob::EstimationProblem; n_slots=max(Threads.nthreads(), 1))

Thread-safe callable likelihood evaluator `ll(θ; slot=0) -> log p(Y | θ)` wiring
`EconomyIR`'s static parameter partition `(θ_ss | θ_dyn | θ_shock | θ_obs)`:
- Skips steady-state solves when only `(θ_dyn, θ_shock, θ_obs)` change
  (including RI/behavioral parameters `κ, ω, λ, m` and HA aggregate/shock parameters).
- Skips RE/SSJ/RI solves when only `(θ_shock, θ_obs)` change.
- Caches HA household steady state and household `HetBlock` SSJ Jacobians across
  aggregate/shock-only draws.
- Lock-free per-worker / per-task partition caches eliminate `ReentrantLock`
  thrashing under parallel SMC, multi-chain RWMH, and threaded Hessians.
- Warm-starts steady states from the last converged solution when `θ_ss` moves.
- Uses exact `ForwardDiff` AD via `_economy_ad_base_ss` +
  `_kalman_loglikelihood_generic` whenever `θ` is a `Vector{<:ForwardDiff.Dual}`!

# Keyword Arguments
- `n_slots::Int=max(Threads.nthreads(), 1)`: number of pre-allocated lock-free worker cache slots.

# Fields
- `prob::P`: underlying [`EstimationProblem`](@ref).
- `cache::Base.Lockable{_PartitionCache,ReentrantLock}`: backwards-compatible accessor wrapping slot 1.
- `caches::Vector{_PartitionCache}`: pre-allocated lock-free per-slot partition caches.
- `owner_task::Task`: task that constructed the evaluator (uses `caches[1]` directly).
- `slot_key::Symbol`: task-local storage key for spawned worker tasks.
- `ss_solves::Threads.Atomic{Int}`: cumulative count of steady-state solves performed.
- `dyn_solves::Threads.Atomic{Int}`: cumulative count of dynamic RE/SSJ/RI solves performed.
- `total_evals::Threads.Atomic{Int}`: total number of likelihood evaluations performed.
- `failures::Threads.Atomic{Int}`: count of failed or non-finite likelihood evaluations.
"""
struct PartitionedLikelihood{P<:EstimationProblem}
    prob::P
    cache::Base.Lockable{_PartitionCache,ReentrantLock}
    caches::Vector{_PartitionCache}
    owner_task::Task
    slot_key::Symbol
    ss_solves::Threads.Atomic{Int}
    dyn_solves::Threads.Atomic{Int}
    total_evals::Threads.Atomic{Int}
    failures::Threads.Atomic{Int}
end

function PartitionedLikelihood(prob::P; n_slots::Int=max(Threads.nthreads(), 1)) where {P<:EstimationProblem}
    ns = max(n_slots, 1)
    caches = _PartitionCache[_PartitionCache() for _ in 1:ns]
    c1 = Base.Lockable(caches[1], ReentrantLock())
    return PartitionedLikelihood{P}(
        prob, c1, caches, current_task(), gensym(:_pl_task_cache),
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))
end

@inline function _pl_worker_cache(pl::PartitionedLikelihood, slot::Int)
    if slot >= 1 && slot <= length(pl.caches)
        return pl.caches[slot]
    elseif slot == 0 && current_task() === pl.owner_task
        return pl.caches[1]
    end
    # Spawned worker task (e.g., _parallel_for_worksteal in SMC or threaded Hessian):
    # strictly task-private cache, lock-free and migration-safe.
    tls = task_local_storage()
    c = get(tls, pl.slot_key, nothing)
    if c === nothing
        c = _PartitionCache()
        tls[pl.slot_key] = c
    end
    return c::_PartitionCache
end

@inline function _pl_supports_ad(prob::EstimationProblem)
    return prob.model isa Economy &&
           !_economy_is_multi_block_dag(prob.model) &&
           !_has_ri_spec(prob.model) &&
           (prob.solver isa Perturbation && prob.solver.order == 1)
end

function _update_ri_problem(base_prob::RationalInattentionProblem{T},
                            param_names::Vector{Symbol},
                            theta::AbstractVector{<:Real},
                            estimate_param::Symbol,
                            builder) where {T<:AbstractFloat}
    pdict = Dict{Symbol,Float64}(param_names[i] => Float64(theta[i]) for i in eachindex(param_names))
    if builder !== nothing
        # Pass extra parameters to user builder, then set capacity/omega
        extra_names = [pn for pn in param_names if !(pn in (:kappa, :capacity, :omega))]
        extra_vals = Float64[pdict[pn] for pn in extra_names]
        rp = builder(extra_vals)
    else
        rp = base_prob
        # Support built-in scalar/AR1 updates for :rho, :sigma, :beta
        A_new = copy(rp.A)
        B_new = copy(rp.B)
        beta_new = rp.beta
        if haskey(pdict, :rho) && size(A_new, 1) == 1
            A_new[1, 1] = T(pdict[:rho])
        end
        if haskey(pdict, :sigma) && size(B_new, 1) == 1
            B_new[1, 1] = T(pdict[:sigma])
        end
        if haskey(pdict, :beta)
            beta_new = T(pdict[:beta])
        end
        rp = RationalInattentionProblem(
            A_new, B_new, rp.H;
            M=rp.M, B_u=rp.B_u, beta=beta_new,
            omega=rp.omega, capacity=rp.capacity, units=rp.units,
            state_names=rp.state_names, shock_names=rp.shock_names,
            action_names=rp.action_names)
    end
    if haskey(pdict, :kappa) || haskey(pdict, :capacity)
        cap_v = haskey(pdict, :kappa) ? pdict[:kappa] : pdict[:capacity]
        cap_v > 0.0 || throw(DomainError(cap_v, "RI capacity must be > 0"))
        return RationalInattentionProblem(
            rp.A, rp.B, rp.H;
            M=rp.M, B_u=rp.B_u, beta=rp.beta,
            capacity=T(cap_v), units=rp.units,
            state_names=rp.state_names, shock_names=rp.shock_names,
            action_names=rp.action_names)
    elseif haskey(pdict, :omega)
        om_v = pdict[:omega]
        om_v > 0.0 || throw(DomainError(om_v, "RI omega must be > 0"))
        return RationalInattentionProblem(
            rp.A, rp.B, rp.H;
            M=rp.M, B_u=rp.B_u, beta=rp.beta,
            omega=T(om_v), units=rp.units,
            state_names=rp.state_names, shock_names=rp.shock_names,
            action_names=rp.action_names)
    end
    return rp
end

function (pl::PartitionedLikelihood)(theta::AbstractVector{S}; slot::Int=0) where {S<:Real}
    Threads.atomic_add!(pl.total_evals, 1)
    prob = pl.prob
    pnames = prob.param_names
    length(theta) == length(pnames) || throw(DimensionMismatch(
        "PartitionedLikelihood: expected $(length(pnames)) parameters, got $(length(theta))."))

    # Exact Dual AD path for flat RA Economy (Perturbation order 1)
    if S <: ForwardDiff.Dual && _pl_supports_ad(prob)
        pdict_d = Dict{Symbol,S}(pnames[i] => theta[i] for i in eachindex(pnames))
        base_d = _economy_ad_base_ss(prob.model, pnames, theta)
        base_d === nothing && return S(-Inf)
        T_obs = size(prob.data, 2)
        comp = compile_observation(prob.observation, base_d, pdict_d;
                                   T_obs=T_obs, econ=prob.model, data=prob.data)
        data_eff = comp.trend_mat === nothing ? prob.data : (S.(prob.data) .- comp.trend_mat)
        return _kalman_loglikelihood_generic(comp.G1, comp.impact, comp.Z, comp.d,
                                             comp.H, comp.Q, data_eff)
    end

    theta_f = Float64[Float64(ForwardDiff.value(x)) for x in theta]
    pdict = Dict{Symbol,Float64}(pnames[i] => theta_f[i] for i in eachindex(pnames))
    part = prob.partition
    T_obs = size(prob.data, 2)
    c = _pl_worker_cache(pl, slot)

    try
        sol = nothing
        econ_eff = prob.model

        if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
            ss_key = Float64[theta_f[i] for i in part.ss_idx]
            dyn_key = Float64[theta_f[i] for i in vcat(part.ss_idx, part.dyn_idx)]
            econ_eff = _economy_with_params(prob.model, pdict)
            ce_eff = _ensure_compiled(econ_eff)

            # Lock-free per-worker partition cache lookup (#1067)
            cached_ss = (c.last_ss !== nothing && c.last_ss_key == ss_key) ? c.last_ss : nothing
            cached_sol = (c.last_sol !== nothing && c.last_dyn_key == dyn_key) ? c.last_sol : nothing
            cached_unit = c.last_unit_impact

            if cached_sol !== nothing && cached_sol isa DSGESolution && !isempty(part.shock_idx) &&
               cached_unit !== nothing
                # Only θ_shock and/or θ_obs changed: skip BOTH SS and RE solve!
                _, L_eps = shock_covariance(econ_eff; θ_free=ce_eff.param_values[1:length(ce_eff.partition.free_params)])
                impact_new = isempty(L_eps) ? cached_unit : Matrix{Float64}(cached_unit * L_eps)
                sol = DSGESolution{Float64}(
                    cached_sol.G1, impact_new, cached_sol.C_sol, cached_sol.eu,
                    cached_sol.method, cached_sol.eigenvalues, cached_sol.spec,
                    cached_sol.linear)
            elseif cached_sol !== nothing && isempty(part.shock_idx)
                # Only θ_obs changed: skip BOTH SS and dynamics solve!
                sol = cached_sol
            else
                # Compute or reuse steady state
                ss_obj = if cached_ss !== nothing
                    EconomySteadyState{Float64}(
                        cached_ss.values, cached_ss.original,
                        copy(ce_eff.param_values[1:length(ce_eff.partition.free_params)]), cached_ss.residual_norm,
                        cached_ss.converged, econ_eff)
                else
                    Threads.atomic_add!(pl.ss_solves, 1)
                    guess = c.last_ss isa EconomySteadyState ? c.last_ss.values : nothing
                    steady_state(econ_eff; initial_guess=guess)
                end

                Threads.atomic_add!(pl.dyn_solves, 1)
                sol = _with_silent_determinacy() do
                    solve(econ_eff, prob.solver; ss=ss_obj)
                end

                # Cache unit-shock impact matrix for θ_shock-only skipping on DSGESolution (#1052).
                unit_imp = nothing
                if sol isa DSGESolution && is_determined(sol) && !isempty(part.shock_idx)
                    L_eps = sol.spec.shock_L
                    ne_s = size(sol.impact, 2)
                    if ne_s == 0 || L_eps === nothing
                        unit_imp = Matrix{Float64}(sol.impact)
                    elseif size(L_eps) == (ne_s, ne_s)
                        Lf = lu(L_eps; check=false)
                        if issuccess(Lf)
                            dU = abs.(diag(Lf.U))
                            dmax = maximum(dU; init=0.0)
                            dmin = minimum(dU; init=0.0)
                            if dmax > 0.0 && dmin > 1e-10 * dmax
                                unit_imp = Matrix{Float64}(sol.impact / Lf)
                            end
                        end
                    end
                    if unit_imp === nothing
                        ε0 = zeros(Float64, length(ce_eff.exog))
                        θ_full_u = Float64.(_build_full_params(ce_eff, ss_obj.params))
                        _, J_cur_u, J_lead_u, J_shock_u = _colored_kernel_jacobians_dyn(
                            ce_eff, ss_obj.values, ε0, θ_full_u)
                        P_mat = J_lead_u * sol.G1 + J_cur_u
                        Pf = lu(P_mat; check=false)
                        if issuccess(Pf)
                            unit_imp = -(Pf \ J_shock_u)
                        end
                    end
                end

                c.last_ss_key = copy(ss_key)
                c.last_ss = ss_obj
                c.last_dyn_key = copy(dyn_key)
                c.last_sol = sol
                c.last_unit_impact = unit_imp
            end

        elseif prob.model isa Economy
            # Multi-block / HA Economy with (θ_hh_ss, θ_agg_dyn, θ_obs) partitioning (#1067)
            ss_key = Float64[theta_f[i] for i in part.ss_idx]
            dyn_key = Float64[theta_f[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
            econ_eff = _economy_with_params(prob.model, pdict)
            if c.last_sol !== nothing && c.last_dyn_key == dyn_key
                sol = c.last_sol
            else
                ss_obj = if c.last_ss !== nothing && c.last_ss_key == ss_key
                    c.last_ss
                else
                    Threads.atomic_add!(pl.ss_solves, 1)
                    steady_state(econ_eff; params=pdict)
                end
                Threads.atomic_add!(pl.dyn_solves, 1)
                sol = _with_silent_determinacy() do
                    solve(econ_eff, prob.solver; ss=ss_obj, params=pdict)
                end
                c.last_ss_key = copy(ss_key)
                c.last_ss = ss_obj
                c.last_dyn_key = copy(dyn_key)
                c.last_sol = sol
            end

        elseif prob.model isa RationalInattentionProblem
            dyn_key = Float64[theta_f[i] for i in part.dyn_idx]
            if c.last_sol !== nothing && c.last_dyn_key == dyn_key
                sol = c.last_sol
            else
                Threads.atomic_add!(pl.dyn_solves, 1)
                rp = _update_ri_problem(prob.model, pnames, theta_f,
                                        prob.ri_estimate_param, prob.ri_param_builder)
                sol = solve_ri_kalman(rp)
                c.last_dyn_key = copy(dyn_key)
                c.last_sol = sol
            end

        elseif prob.model isa _CompiledSpec
            ss_key = Float64[theta_f[i] for i in part.ss_idx]
            dyn_key = Float64[theta_f[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
            if c.last_sol !== nothing && c.last_dyn_key == dyn_key
                sol = c.last_sol
            else
                if _spec_has_household(prob.model)
                    ns = _update_ha_params(prob.model, pnames, theta_f)
                    Th = prob.solver isa SSJ ? prob.solver.T_horizon : _HA_DEFAULT_T_HORIZON
                    nred = prob.solver isa SSJ ? prob.solver.n_reduced : 15
                    if c.last_ss !== nothing && c.last_ss_key == ss_key
                        # Reuse household SS + cached HetBlock SSJ Jacobians (#1067)
                        Threads.atomic_add!(pl.dyn_solves, 1)
                        sol = solve(ns; method=:ssj, ss=c.last_ss,
                                    cached_block_jacs=c.last_block_jacs,
                                    T_horizon=Th, n_reduced=nred)
                        c.last_dyn_key = copy(dyn_key)
                        c.last_sol = sol
                    else
                        Threads.atomic_add!(pl.ss_solves, 1)
                        Threads.atomic_add!(pl.dyn_solves, 1)
                        ss_obj = compute_steady_state(ns)
                        jac_cache = Dict{Symbol,Any}()
                        sol = solve(ns; method=:ssj, ss=ss_obj,
                                    cached_block_jacs=jac_cache,
                                    T_horizon=Th, n_reduced=nred)
                        c.last_ss_key = copy(ss_key)
                        c.last_ss = ss_obj
                        c.last_block_jacs = jac_cache
                        c.last_dyn_key = copy(dyn_key)
                        c.last_sol = sol
                    end
                else
                    Threads.atomic_add!(pl.ss_solves, 1)
                    Threads.atomic_add!(pl.dyn_solves, 1)
                    npv = copy(prob.model.param_values)
                    for (i, pn) in enumerate(pnames)
                        haskey(npv, pn) && (npv[pn] = theta_f[i])
                    end
                    ns_raw = _respec(prob.model, npv)
                    guess = (c.last_ss isa Vector{Float64} && length(c.last_ss) == ns_raw.n_endog) ?
                            c.last_ss : nothing
                    ns = if guess !== nothing
                        try
                            compute_steady_state(ns_raw; initial_guess=guess)
                        catch e_ss
                            (_benign_solve_error(e_ss) || e_ss isa DomainError || e_ss isa SpecificationError) || rethrow(e_ss)
                            compute_steady_state(ns_raw)
                        end
                    else
                        compute_steady_state(ns_raw)
                    end
                    sol = _solve_compiled_spec_with_solver(ns, prob.solver)
                    if !isempty(ns.steady_state) && all(isfinite, ns.steady_state)
                        c.last_ss = copy(ns.steady_state)
                    end
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                end
            end
        end

        sol === nothing && (Threads.atomic_add!(pl.failures, 1); return Float64(-Inf))
        if (sol isa DSGESolution || sol isa PerturbationSolution || sol isa ProjectionSolution ||
            sol isa HADSGESolution || sol isa SSJEconomySolution ||
            sol isa StickyInfoSolution || sol isa GERISolution || sol isa DispersedInfoSolution) && !is_determined(sol)
            Threads.atomic_add!(pl.failures, 1)
            return Float64(-Inf)
        end

        if sol isa StickyInfoSolution && prob.solver isa StickyInfo && prob.solver.likelihood === :whittle
            ll = whittle_loglikelihood(sol, prob.observation, prob.data;
                                       theta_obs=pdict, econ=econ_eff)
        else
            pdict_obs = prob.model isa _CompiledSpec ?
                merge(Dict{Symbol,Float64}(prob.model.param_values), pdict) : pdict
            comp = compile_observation(prob.observation, _obs_sol_arg(sol), pdict_obs;
                                       T_obs=T_obs, econ=(econ_eff isa Economy ? econ_eff : nothing),
                                       data=prob.data)
            data_eff = comp.trend_mat === nothing ? prob.data : (prob.data .- comp.trend_mat)
            # Reuse cached eigenvalues on DSGESolution when state transition was not augmented (#1066)
            is_stat_cached = if sol isa DSGESolution && !isempty(sol.eigenvalues) &&
                                comp.state_space.G1 === sol.G1
                maximum(abs, sol.eigenvalues) < 1.0 - 1e-6
            else
                nothing
            end
            ll = _kalman_loglikelihood(comp.state_space, Matrix{Float64}(data_eff);
                                       is_stationary=is_stat_cached)
        end
        if isfinite(ll)
            return ll
        else
            Threads.atomic_add!(pl.failures, 1)
            return Float64(-Inf)
        end
    catch e
        if _benign_solve_error(e) || e isa DomainError || e isa SpecificationError
            Threads.atomic_add!(pl.failures, 1)
            return Float64(-Inf)
        end
        rethrow(e)
    end
end

function _solve_problem_at_theta(prob::EstimationProblem, theta::AbstractVector{<:Real})
    pnames = prob.param_names
    pdict = Dict{Symbol,Float64}(pnames[i] => Float64(theta[i]) for i in eachindex(pnames))
    if prob.model isa Economy
        econ_eff = _economy_with_params(prob.model, pdict)
        if _economy_is_multi_block_dag(econ_eff)
            ss_obj = steady_state(econ_eff; params=pdict)
            sol = _with_silent_determinacy() do
                solve(econ_eff, prob.solver; ss=ss_obj, params=pdict)
            end
        else
            ss_obj = steady_state(econ_eff)
            sol = _with_silent_determinacy() do
                solve(econ_eff, prob.solver; ss=ss_obj)
            end
        end
        comp = compile_observation(prob.observation, _obs_sol_arg(sol), pdict;
                                   T_obs=size(prob.data, 2), econ=econ_eff, data=prob.data)
        return econ_eff, sol, comp
    elseif prob.model isa RationalInattentionProblem
        rp = _update_ri_problem(prob.model, pnames, Float64.(theta),
                                prob.ri_estimate_param, prob.ri_param_builder)
        sol = solve_ri_kalman(rp)
        comp = compile_observation(prob.observation, sol, pdict;
                                   T_obs=size(prob.data, 2), econ=nothing, data=prob.data)
        return rp, sol, comp
    elseif prob.model isa _CompiledSpec
        if _spec_has_household(prob.model)
            ns = _update_ha_params(prob.model, pnames, Float64.(theta))
            sol = solve(ns; method=:ssj,
                        T_horizon=(prob.solver isa SSJ ? prob.solver.T_horizon : _HA_DEFAULT_T_HORIZON),
                        n_reduced=(prob.solver isa SSJ ? prob.solver.n_reduced : 15))
        else
            npv = copy(prob.model.param_values)
            for (i, pn) in enumerate(pnames)
                haskey(npv, pn) && (npv[pn] = Float64(theta[i]))
            end
            ns = compute_steady_state(_respec(prob.model, npv))
            sol = _solve_compiled_spec_with_solver(ns, prob.solver)
        end
        pdict_obs = merge(Dict{Symbol,Float64}(ns.param_values), pdict)
        comp = compile_observation(prob.observation, _obs_sol_arg(sol), pdict_obs;
                                   T_obs=size(prob.data, 2), econ=nothing, data=prob.data)
        return ns, sol, comp
    end
    throw(ArgumentError("Unsupported model type $(typeof(prob.model)) in EstimationProblem."))
end

# =============================================================================
# Unified Estimation Verbs on EstimationProblem
# =============================================================================

function _problem_bounds(prob::EstimationProblem)
    n = length(prob.param_names)
    if prob.priors !== nothing
        return copy(prob.priors.lower), copy(prob.priors.upper)
    end
    lb = fill(-Inf, n)
    ub = fill(Inf, n)

    # Inherit declared finite parameter bounds & shock std positivity from model/obs (#1144)
    decl_bounds = Dict{Symbol,Tuple{Float64,Float64}}()
    shock_std_params = Set{Symbol}()
    if prob.model isa Economy
        for p in prob.model.ir.parameters
            decl_bounds[p.name] = p.bounds
        end
        for sh in prob.model.ir.shocks
            sh.std_param !== nothing && push!(shock_std_params, sh.std_param)
        end
        for blk in prob.model.blocks
            b = _econ_unwrap_block(blk)
            if b isa EquationBlock
                for p in b.ir.parameters
                    decl_bounds[p.name] = p.bounds
                end
                for sh in b.ir.shocks
                    sh.std_param !== nothing && push!(shock_std_params, sh.std_param)
                end
            elseif b isa AgentBlock
                for p in b.ir.parameters
                    decl_bounds[p.name] = p.bounds
                end
            end
        end
    end
    if prob.observation isa ObservationModel
        for p in prob.observation.params
            decl_bounds[p.name] = p.bounds
        end
    end

    for (i, pn) in enumerate(prob.param_names)
        if haskey(decl_bounds, pn)
            lo_d, hi_d = decl_bounds[pn]
            isfinite(lo_d) && (lb[i] = max(lb[i], lo_d))
            isfinite(hi_d) && (ub[i] = min(ub[i], hi_d))
        end
        pstr = string(pn)
        if pn in (:kappa, :capacity, :omega)
            lb[i] = max(lb[i], 1e-6)
        elseif pn in shock_std_params || startswith(pstr, "sigma") ||
               startswith(pstr, "σ") || startswith(pstr, "sd_")
            lb[i] = max(lb[i], 1e-6)
        end
    end
    return lb, ub
end

"""
    estimate_mode(prob::EstimationProblem; optimizer=:lbfgs, transform=true,
                  f_reltol=1e-8, max_iter=500) -> PosteriorMode{Float64}

Compute the posterior mode (or MLE when `prob.priors === nothing`) and exact
Laplace Hessian on `prob`, using `ForwardDiff` gradients through the compiled
`TapeKernel` + implicit RE differentiation when available.

# Keyword Arguments
- `optimizer::Symbol=:lbfgs`: optimization algorithm (`:lbfgs`, `:bfgs`, or `:nelder_mead`).
- `transform::Bool=true`: optimize in unconstrained transformed parameter space.
- `f_reltol::Real=1e-8`: relative objective convergence tolerance.
- `max_iter::Int=500`: maximum optimizer iterations.
"""
function estimate_mode(prob::EstimationProblem;
                        optimizer::Symbol=:lbfgs,
                        transform::Bool=true,
                        f_reltol::Real=1e-8,
                        max_iter::Int=500)
    pl = PartitionedLikelihood(prob)
    d = length(prob.param_names)
    lb, ub = _problem_bounds(prob)
    penalty = 1e10

    function logpost(theta::AbstractVector{S}) where {S<:Real}
        try
            lp = prob.priors === nothing ? zero(S) : logprior(prob.priors, theta)
            isfinite(ForwardDiff.value(lp)) || return S(-penalty)
            ll = pl(theta)
            isfinite(ForwardDiff.value(ll)) || return S(-penalty)
            return ll + lp
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa ArgumentError || e isa SpecificationError) || rethrow(e)
            return S(-penalty)
        end
    end

    theta_start = copy(prob.theta0)
    for i in 1:d
        span = isfinite(lb[i]) && isfinite(ub[i]) ? ub[i] - lb[i] : 1.0
        margin = 1e-6 * span
        isfinite(lb[i]) && theta_start[i] <= lb[i] && (theta_start[i] = lb[i] + margin)
        isfinite(ub[i]) && theta_start[i] >= ub[i] && (theta_start[i] = ub[i] - margin)
    end

    local res, theta_star
    ad_mode = _pl_supports_ad(prob) ? :auto : :fd
    if transform && any(i -> isfinite(lb[i]) || isfinite(ub[i]), 1:d)
        pt = ParameterTransform(lb, ub)
        phi0 = to_unconstrained(pt, theta_start)
        obj_phi = phi -> -logpost(to_constrained(pt, phi))
        res = _minimize_unconstrained(obj_phi, phi0; method=optimizer, ad=ad_mode,
                                      f_reltol=Float64(f_reltol), iterations=max_iter)
        theta_star = to_constrained(pt, res.minimizer)
    else
        obj = theta -> -logpost(theta)
        res = _minimize_unconstrained(obj, theta_start; method=optimizer, ad=ad_mode,
                                      f_reltol=Float64(f_reltol), iterations=max_iter)
        theta_star = Float64.(res.minimizer)
    end

    ll_star = pl(theta_star)
    lpost_star = logpost(theta_star)
    negpost = theta -> -logpost(theta)

    # Compute Hessian via threaded bound-safe central FD of exact ForwardDiff.gradient
    # (avoiding triple-nested Dual{Dual{Dual}} in ForwardDiff.hessian), falling back to
    # threaded bound-clamped FD of negpost (#1066, A16).
    H = nothing
    if _pl_supports_ad(prob)
        try
            th_star_val = copy(theta_star)
            g0_ad = nothing
            H_ad = Matrix{Float64}(undef, d, d)
            cols_ok = fill(true, d)
            _parallel_for(d; threaded=true) do j
                dist_lo = isfinite(lb[j]) ? (th_star_val[j] - lb[j]) : Inf
                dist_hi = isfinite(ub[j]) ? (ub[j] - th_star_val[j]) : Inf
                h_base = 1e-6 * max(abs(th_star_val[j]), 1e-2)
                if dist_lo > 1e-12 && dist_hi > 1e-12
                    h_j = min(h_base, 0.25 * min(dist_lo, dist_hi))
                    if !(h_j > 0.0)
                        cols_ok[j] = false
                        return
                    end
                    th_p = copy(th_star_val); th_p[j] += h_j
                    th_m = copy(th_star_val); th_m[j] -= h_j
                    gp = ForwardDiff.gradient(negpost, th_p)
                    gm = ForwardDiff.gradient(negpost, th_m)
                    if all(isfinite, gp) && all(isfinite, gm)
                        col_j = (gp .- gm) ./ (2.0 * h_j)
                        @inbounds for i in 1:d
                            H_ad[i, j] = col_j[i]
                        end
                    else
                        cols_ok[j] = false
                    end
                elseif dist_hi > 1e-10
                    h_j = min(h_base, 0.25 * dist_hi)
                    th_p = copy(th_star_val); th_p[j] += h_j
                    g0_loc = ForwardDiff.gradient(negpost, th_star_val)
                    gp = ForwardDiff.gradient(negpost, th_p)
                    if all(isfinite, g0_loc) && all(isfinite, gp) && h_j > 0.0
                        col_j = (gp .- g0_loc) ./ h_j
                        @inbounds for i in 1:d
                            H_ad[i, j] = col_j[i]
                        end
                    else
                        cols_ok[j] = false
                    end
                elseif dist_lo > 1e-10
                    h_j = min(h_base, 0.25 * dist_lo)
                    th_m = copy(th_star_val); th_m[j] -= h_j
                    g0_loc = ForwardDiff.gradient(negpost, th_star_val)
                    gm = ForwardDiff.gradient(negpost, th_m)
                    if all(isfinite, g0_loc) && all(isfinite, gm) && h_j > 0.0
                        col_j = (g0_loc .- gm) ./ h_j
                        @inbounds for i in 1:d
                            H_ad[i, j] = col_j[i]
                        end
                    else
                        cols_ok[j] = false
                    end
                else
                    cols_ok[j] = false
                end
            end
            if all(cols_ok) && all(isfinite, H_ad)
                H = H_ad
            end
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError || e isa MethodError) || rethrow(e)
            H = nothing
        end
    end
    if H === nothing
        H = _bounded_numerical_hessian(negpost, theta_star, lb, ub; eps_step=1e-4, threaded=true)
    end
    H = Matrix{Float64}((H + H') / 2)
    Hh = Hermitian(H)
    local inv_H, laplace_ml
    if all(isfinite, H) && isposdef(Hh)
        inv_H = Matrix{Float64}(robust_inv(Hh))
        laplace_ml = lpost_star + d / 2 * log(2 * pi) - logdet_safe(H) / 2
    else
        diag_fb = [isfinite(H[i, i]) && H[i, i] > 0 ? 1.0 / H[i, i] : NaN for i in 1:d]
        inv_H = Matrix{Float64}(Diagonal(diag_fb))
        laplace_ml = NaN
    end
    return PosteriorMode{Float64}(theta_star, inv_H, H, lpost_star, ll_star,
                                  laplace_ml, copy(prob.param_names),
                                  res.converged, res.iterations,
                                  prob.priors === nothing)
end

"""
    estimate(prob::EstimationProblem, algo::AbstractEstimator;
             rng=Random.default_rng(), seed=nothing,
             parallel=:threads, workers=nothing)

Unified estimation verb dispatching on the typed estimator `algo`:
- [`MLE`](@ref): maximum likelihood / posterior mode (plus boundary-mixture
  `½ χ²(0) + ½ χ²(1)` LR test against FIRE on RI problems)
- [`SMC`](@ref) / [`SMC2`](@ref) / [`RWMH`](@ref) / [`HMC`](@ref) / [`NUTS`](@ref):
  Bayesian posterior sampling returning [`BayesianDSGE`](@ref); accepts optional
  `parallel::Symbol=:threads` (`:threads`, `:distributed`, or `:auto`) and
  `workers::Union{Nothing,AbstractVector{Int}}=nothing` when `Distributed` is loaded
- [`DSGEVAR`](@ref): Del Negro–Schorfheide DSGE-VAR(λ) returning [`DSGEVARPosterior`](@ref)
- [`IRFMatching`](@ref) / [`SMM`](@ref) / [`AnalyticalGMM`](@ref): frequentist
  moment estimation returning [`DSGEEstimation`](@ref)
"""
function Distributions.estimate(prob::EstimationProblem, algo::MLE;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    pm = estimate_mode(prob; optimizer=algo.optimizer, transform=algo.transform,
                       f_reltol=algo.f_reltol, max_iter=algo.max_iter)
    # On RationalInattentionProblem, enrich with exact boundary-mixture ½χ²(0)+½χ²(1) LR test
    if prob.model isa RationalInattentionProblem
        rp_hat, sol_hat, comp_hat = _solve_problem_at_theta(prob, pm.mode)
        # Full-information (κ → ∞) Kalman log-likelihood at estimated structural parameters
        n_x = size(rp_hat.A, 1)
        n_shk = size(rp_hat.B, 2)
        C_fi = Matrix{Float64}(I, n_x, n_x)
        D_fi = zeros(Float64, n_x, n_shk)
        base_fi = (G1=Matrix{Float64}(rp_hat.A), impact=Matrix{Float64}(rp_hat.B),
                   C_map=C_fi, D_map=D_fi, Q=Matrix{Float64}(I, n_shk, n_shk),
                   var_syms=(isempty(rp_hat.state_names) ? Symbol[:x] : Symbol.(rp_hat.state_names)),
                   ss_vec=zeros(Float64, n_x), is_ri=false, ri_nx=0, ri_A=nothing)
        pdict_hat = Dict{Symbol,Float64}(prob.param_names[i] => pm.mode[i] for i in eachindex(prob.param_names))
        comp_fi = compile_observation(prob.observation, base_fi, pdict_hat;
                                      T_obs=size(prob.data, 2), data=prob.data)
        data_fi = comp_fi.trend_mat === nothing ? prob.data : (prob.data .- comp_fi.trend_mat)
        ll_fi = _kalman_loglikelihood(comp_fi.state_space, Matrix{Float64}(data_fi))
        lr_stat = max(0.0, 2.0 * (pm.log_likelihood - ll_fi))
        # Exact Chernoff (1954) / Self & Liang (1987) boundary-mixture ½χ²(0) + ½χ²(1) p-value!
        lr_pval = lr_stat <= 0.0 ? 1.0 : 0.5 * ccdf(Chisq(1), lr_stat)
        k = length(pm.mode)
        T_obs = size(prob.data, 2)
        se = [isfinite(pm.inv_hessian[i, i]) && pm.inv_hessian[i, i] > 0 ? sqrt(pm.inv_hessian[i, i]) : NaN for i in 1:k]
        cap_used = sol_hat.problem.units === :bits ? sol_hat.capacity_bits : sol_hat.capacity_nats
        return RIEstimationResult{Float64}(
            pm.mode, string.(pm.param_names), pm.inv_hessian, se,
            cap_used, sol_hat.omega,
            pm.log_likelihood, ll_fi, lr_stat, lr_pval,
            -2.0 * pm.log_likelihood + 2.0 * k,
            -2.0 * pm.log_likelihood + log(T_obs) * k,
            T_obs, :mle, prob.ri_estimate_param, sol_hat,
            zeros(Float64, 0, 0), NaN, pm.converged, nothing)
    end
    return pm
end

function _prior_for_prob(prob::EstimationProblem)
    prob.priors === nothing && throw(ArgumentError(
        "estimate: Bayesian estimators (SMC/SMC2/RWMH/DSGEVAR) require `priors` on EstimationProblem."))
    return prob.priors
end

function _build_prob_bayes_result(prob::EstimationProblem,
                                  draws::Matrix{Float64},
                                  log_post::Vector{Float64},
                                  log_ml::Float64,
                                  method_sym::Symbol,
                                  acc_rate::Float64,
                                  ess_hist::Vector{Float64},
                                  phi_sched::Vector{Float64},
                                  pl::PartitionedLikelihood;
                                  n_chains::Int=1,
                                  manifest=nothing,
                                  post_draws::Union{Nothing,Matrix{Float64}}=nothing,
                                  post_log_post::Union{Nothing,Vector{Float64}}=nothing)
    ps = _prior_for_prob(prob)
    dp = _prior_spec_to_base_dsge_prior(ps)
    eff_draws = post_draws === nothing ? draws : post_draws
    eff_lp = post_log_post === nothing ? log_post : post_log_post
    theta_mean = vec(mean(eff_draws; dims=1))
    best_idx = argmax(eff_lp)
    theta_best = vec(eff_draws[best_idx, :])
    local sol_res, ss_res, solved_at
    sol_res = nothing
    ss_res = nothing
    solved_at = :posterior_mean
    for (th_c, tag) in ((theta_mean, :posterior_mean), (theta_best, :highest_posterior_draw))
        try
            _, s_c, comp_c = _solve_problem_at_theta(prob, th_c)
            sol_res = s_c
            ss_res = comp_c.state_space
            solved_at = tag
            break
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
        end
    end
    sol_res === nothing && throw(ConvergenceError(
        "estimate: neither posterior mean nor highest-posterior draw solved cleanly.";
        iters=size(draws, 1)))
    solver_sym = prob.solver isa SSJ ? :ssj :
                 (prob.solver isa RationalInattention ? :ri :
                  (prob.solver isa Perturbation ? :perturbation :
                   (prob.solver isa Projection ? :projection :
                    (prob.solver isa PFI ? :pfi :
                     (prob.solver isa VFI ? :vfi : :gensys)))))
    return BayesianDSGE{Float64}(
        draws, log_post, copy(prob.param_names), dp,
        log_ml, method_sym, acc_rate, ess_hist, phi_sched,
        prob.model, sol_res, ss_res,
        pl.failures[], pl.total_evals[], solved_at,
        copy(prob.data), copy(prob.observation.obs_names),
        nothing, solver_sym, (estimation_problem=prob,),
        prob.prefilter, nothing;
        n_chains=n_chains, manifest=manifest)
end

function _prob_smc_partition_blocks(prob::EstimationProblem, n_blocks::Int)
    d = length(prob.param_names)
    (n_blocks <= 1 || d <= 1) && return (:random, nothing)
    part = prob.partition
    struct_idx = vcat(part.ss_idx, part.dyn_idx)
    fast_idx = vcat(part.shock_idx, part.obs_idx)
    # Build tier-aligned blocks that NEVER mix structural (SS/dyn) with fast-path (shock/obs) params
    tiers = Vector{Int}[]
    if n_blocks == 2
        !isempty(struct_idx) && push!(tiers, copy(struct_idx))
        !isempty(fast_idx) && push!(tiers, copy(fast_idx))
    else
        !isempty(part.ss_idx) && push!(tiers, copy(part.ss_idx))
        !isempty(part.dyn_idx) && push!(tiers, copy(part.dyn_idx))
        !isempty(fast_idx) && push!(tiers, copy(fast_idx))
    end
    length(tiers) <= 1 && return (:random, nothing)
    target_B = min(n_blocks, d)
    while length(tiers) < target_B
        bi = argmax(length.(tiers))
        length(tiers[bi]) <= 1 && break
        blk = tiers[bi]
        mid = cld(length(blk), 2)
        splice!(tiers, bi, [blk[1:mid], blk[(mid + 1):end]])
    end
    return (:partitioned, tiers)
end

# =============================================================================
# Distributed Session Worker Helpers for SMC, RWMH, and SMC2 (#1088)
# =============================================================================

function _dist_smc_init(prob::EstimationProblem, dp::DSGEPrior{Float64}, has_joints::Bool)
    ps = _prior_for_prob(prob)
    pl = PartitionedLikelihood(prob; n_slots=1)
    return (prob=prob, ps=ps, dp=dp, pl=pl, has_joints=has_joints)
end

@inline function _dist_smc_eval_one(st, th::Vector{Float64})::Float64
    if !st.has_joints
        return st.pl(th; slot=1)
    end
    jp = logprior(st.ps, th)
    isfinite(jp) || return -Inf
    ll_v = st.pl(th; slot=1)
    isfinite(ll_v) || return -Inf
    return ll_v + jp - _log_prior(th, st.dp)
end

function _dist_smc_eval_chunk(st, theta_chunk::Matrix{Float64})
    m = size(theta_chunk, 2)
    e0, f0, s0, d0 = st.pl.total_evals[], st.pl.failures[], st.pl.ss_solves[], st.pl.dyn_solves[]
    lls = Vector{Float64}(undef, m)
    for k in 1:m
        lls[k] = _dist_smc_eval_one(st, theta_chunk[:, k])
    end
    return (lls,
            st.pl.total_evals[] - e0, st.pl.failures[] - f0,
            st.pl.ss_solves[] - s0, st.pl.dyn_solves[] - d0)
end

function _dist_smc_mutate_chunk(st, item)
    phi, n_mh_steps, theta_chunk, ll_chunk, lp_chunk, seeds_chunk,
        use_blocking, L_full, blocks, block_Ls = item
    n_params, m = size(theta_chunk)
    dp = st.dp
    e0, f0, s0, d0 = st.pl.total_evals[], st.pl.failures[], st.pl.ss_solves[], st.pl.dyn_solves[]
    theta_out = copy(theta_chunk)
    ll_out = copy(ll_chunk)
    lp_out = copy(lp_chunk)
    acc_tot = 0
    prop_tot = 0
    for loc in 1:m
        thread_rng = Random.Xoshiro(seeds_chunk[loc])
        theta_j = theta_out[:, loc]
        ll_j = ll_out[loc]
        lp_j = lp_out[loc]
        for _ in 1:n_mh_steps
            if use_blocking
                for b in eachindex(blocks)
                    I_b = blocks[b]
                    L_b = block_Ls[b]
                    z_b = randn(thread_rng, Float64, length(I_b))
                    step_b = L_b * z_b
                    theta_star = copy(theta_j)
                    @inbounds for q in eachindex(I_b)
                        theta_star[I_b[q]] += step_b[q]
                    end
                    lp_star = _log_prior(theta_star, dp)
                    if lp_star == -Inf
                        prop_tot += 1
                        continue
                    end
                    ll_star = _dist_smc_eval_one(st, theta_star)
                    if ll_star == -Inf
                        prop_tot += 1
                        continue
                    end
                    log_alpha = (phi * ll_star + lp_star) - (phi * ll_j + lp_j)
                    if log(rand(thread_rng, Float64)) < log_alpha
                        theta_j = theta_star
                        ll_j = ll_star
                        lp_j = lp_star
                        acc_tot += 1
                    end
                    prop_tot += 1
                end
            else
                z = randn(thread_rng, Float64, n_params)
                theta_star = theta_j + L_full * z
                lp_star = _log_prior(theta_star, dp)
                if lp_star == -Inf
                    prop_tot += 1
                    continue
                end
                ll_star = _dist_smc_eval_one(st, theta_star)
                if ll_star == -Inf
                    prop_tot += 1
                    continue
                end
                log_alpha = (phi * ll_star + lp_star) - (phi * ll_j + lp_j)
                if log(rand(thread_rng, Float64)) < log_alpha
                    theta_j = theta_star
                    ll_j = ll_star
                    lp_j = lp_star
                    acc_tot += 1
                end
                prop_tot += 1
            end
        end
        theta_out[:, loc] = theta_j
        ll_out[loc] = ll_j
        lp_out[loc] = lp_j
    end
    return (theta_out, ll_out, lp_out, acc_tot, prop_tot,
            st.pl.total_evals[] - e0, st.pl.failures[] - f0,
            st.pl.ss_solves[] - s0, st.pl.dyn_solves[] - d0)
end

function _build_smc_dist_hooks(sid::UInt64, wpids::Vector{Int}, pl::PartitionedLikelihood)
    nw_dist = max(length(wpids), 1)
    eval_all = function (theta_particles::Matrix{Float64})
        N = size(theta_particles, 2)
        ranges = _chunk_ranges(N, min(nw_dist, N))
        chunks = Matrix{Float64}[Matrix{Float64}(theta_particles[:, r]) for r in ranges]
        outs = _distributed_session_map(_dist_smc_eval_chunk, sid, chunks, wpids)
        lls = Vector{Float64}(undef, N)
        for (r, out) in zip(ranges, outs)
            lls_k, de, df, ds, dd = out
            lls[r] .= lls_k
            Threads.atomic_add!(pl.total_evals, de)
            Threads.atomic_add!(pl.failures, df)
            Threads.atomic_add!(pl.ss_solves, ds)
            Threads.atomic_add!(pl.dyn_solves, dd)
        end
        return lls
    end
    mutate_all = function (theta_particles::Matrix{Float64},
                           log_likelihoods::Vector{Float64},
                           log_priors::Vector{Float64},
                           phi::Float64, n_mh_steps::Int,
                           particle_seeds::Vector{UInt64},
                           use_blocking::Bool, L_full, blocks, block_Ls)
        N = size(theta_particles, 2)
        ranges = _chunk_ranges(N, min(nw_dist, N))
        items = Any[
            (phi, n_mh_steps,
             Matrix{Float64}(theta_particles[:, r]),
             Vector{Float64}(log_likelihoods[r]),
             Vector{Float64}(log_priors[r]),
             Vector{UInt64}(particle_seeds[r]),
             use_blocking, L_full, blocks, block_Ls)
            for r in ranges
        ]
        outs = _distributed_session_map(_dist_smc_mutate_chunk, sid, items, wpids)
        acc_tot = 0
        prop_tot = 0
        for (r, out) in zip(ranges, outs)
            th_k, ll_k, lp_k, a_k, p_k, de, df, ds, dd = out
            theta_particles[:, r] .= th_k
            log_likelihoods[r] .= ll_k
            log_priors[r] .= lp_k
            acc_tot += a_k
            prop_tot += p_k
            Threads.atomic_add!(pl.total_evals, de)
            Threads.atomic_add!(pl.failures, df)
            Threads.atomic_add!(pl.ss_solves, ds)
            Threads.atomic_add!(pl.dyn_solves, dd)
        end
        return (acc_tot, prop_tot)
    end
    return (eval_all=eval_all, mutate_all=mutate_all)
end

function Distributions.estimate(prob::EstimationProblem, algo::SMC;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing,
                  parallel::Symbol=:threads,
                  workers::Union{Nothing,AbstractVector{Int}}=nothing)
    backend = _resolve_parallel_backend(parallel, workers)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    pl = PartitionedLikelihood(prob; n_slots=(_should_thread() ? max(_default_qz_threads(), 1) : 1))
    ll_fn = _SlottedLikelihood((th, slot) -> pl(th; slot=slot))
    blk_strat, fixed_blks = _prob_smc_partition_blocks(prob, algo.n_blocks)

    # Support BOTH independent and joint PriorSpec via generic _smc_from_likelihood
    has_joints = !isempty(ps.joints)
    dp = _prior_spec_to_base_dsge_prior(ps)
    smc_manifest = capture_manifest(; seed=seed, rng=rng_eff, data=prob.data, spec=prob.model,
        settings=Dict{String,Any}(
            "method" => "smc",
            "n_smc" => algo.n_smc,
            "n_mh_steps" => algo.n_mh_steps,
            "ess_target" => algo.ess_target,
            "n_blocks" => algo.n_blocks,
            "max_stages" => algo.max_stages,
            "min_dphi" => algo.min_dphi,
        ))

    function _run_smc_core(dist_hooks)
        if !has_joints
            state = _smc_from_likelihood(ll_fn, copy(prob.param_names), dp, copy(prob.theta0);
                                         n_smc=algo.n_smc, n_mh_steps=algo.n_mh_steps,
                                         ess_target=algo.ess_target, n_blocks=algo.n_blocks,
                                         block_strategy=blk_strat, fixed_blocks=fixed_blks,
                                         max_stages=algo.max_stages, min_dphi=algo.min_dphi,
                                         dist_hooks=dist_hooks, rng=rng_eff)
            draws = Matrix{Float64}(state.theta_particles')
            log_post = state.log_likelihoods .+ state.log_priors
            acc = isempty(state.acceptance_rates) ? 0.0 : last(state.acceptance_rates)
            return _build_prob_bayes_result(prob, draws, log_post, state.log_marginal_likelihood,
                                            :smc, acc, state.ess_history, state.phi_schedule, pl;
                                            manifest=smc_manifest)
        else
            # Joint-prior SMC: fold joint prior correction into effective likelihood over independent base
            base_lp = th -> _log_prior(th, dp)
            eff_ll = _SlottedLikelihood((th, slot) -> begin
                jp = logprior(ps, th)
                isfinite(jp) || return -Inf
                ll_v = pl(th; slot=slot)
                isfinite(ll_v) || return -Inf
                return ll_v + jp - base_lp(th)
            end)
            state = _smc_from_likelihood(eff_ll, copy(prob.param_names), dp, copy(prob.theta0);
                                         n_smc=algo.n_smc, n_mh_steps=algo.n_mh_steps,
                                         ess_target=algo.ess_target, n_blocks=algo.n_blocks,
                                         block_strategy=blk_strat, fixed_blocks=fixed_blks,
                                         max_stages=algo.max_stages, min_dphi=algo.min_dphi,
                                         dist_hooks=dist_hooks, rng=rng_eff)
            draws = Matrix{Float64}(state.theta_particles')
            log_post = Float64[pl(vec(draws[i, :]); slot=1) + logprior(ps, vec(draws[i, :])) for i in 1:size(draws, 1)]
            acc = isempty(state.acceptance_rates) ? 0.0 : last(state.acceptance_rates)
            return _build_prob_bayes_result(prob, draws, log_post, state.log_marginal_likelihood,
                                            :smc, acc, state.ess_history, state.phi_schedule, pl;
                                            manifest=smc_manifest)
        end
    end

    if backend === :distributed
        sid, wpids = _distributed_session_open(_dist_smc_init, (prob, dp, has_joints), workers)
        try
            dist_hooks = _build_smc_dist_hooks(sid, wpids, pl)
            return _run_smc_core(dist_hooks)
        finally
            _distributed_session_close(sid, wpids)
        end
    end
    return _run_smc_core(nothing)
end

function _clamp_interior_prior!(th::Vector{Float64}, ps::PriorSpec)
    @inbounds for i in eachindex(th)
        lo, hi = ps.lower[i], ps.upper[i]
        span = isfinite(lo) && isfinite(hi) ? (hi - lo) : max(abs(th[i]), 1.0)
        margin = 1e-6 * span
        if isfinite(lo) && th[i] <= lo
            th[i] = lo + margin
        end
        if isfinite(hi) && th[i] >= hi
            th[i] = hi - margin
        end
    end
    return th
end

function _rwmh_run_single_chain(ps::PriorSpec, pl::PartitionedLikelihood, algo::RWMH,
                                theta_init::Vector{Float64}, init_cov::Matrix{Float64},
                                c_rng::AbstractRNG, perturb::Bool, chain_slot::Int)
    d = length(theta_init)
    th_cur = _clamp_interior_prior!(copy(theta_init), ps)
    if perturb
        for _ in 1:30
            cand = _clamp_interior_prior!(th_cur .+ max(algo.proposal_scale, 0.01) .* randn(c_rng, d), ps)
            if isfinite(logprior(ps, cand)) && isfinite(pl(cand; slot=chain_slot))
                th_cur = cand
                break
            end
        end
    end
    ll_cur = pl(th_cur; slot=chain_slot)
    lp_cur = logprior(ps, th_cur)
    if !isfinite(ll_cur) || !isfinite(lp_cur)
        found_init = false
        for attempt in 1:100
            cand = attempt <= 40 ?
                _clamp_interior_prior!(th_cur .+ max(algo.proposal_scale, 0.01) .* randn(c_rng, d), ps) :
                _clamp_interior_prior!(sample_prior(c_rng, ps), ps)
            lp_c = logprior(ps, cand)
            isfinite(lp_c) || continue
            ll_c = pl(cand; slot=chain_slot)
            if isfinite(ll_c)
                th_cur = cand
                ll_cur = ll_c
                lp_cur = lp_c
                found_init = true
                break
            end
        end
        found_init || throw(ConvergenceError(
            "estimate(prob, RWMH()): initial parameter vector and 100 perturbed/prior candidates all produced non-finite log-posterior — check theta0, model determinacy, and prior support.";
            iters=0))
    end
    y_cur = algo.transform ? to_unconstrained(ps.transform, th_cur) : copy(th_cur)
    lj_cur = algo.transform ? log_jacobian(ps.transform, y_cur) : 0.0

    draws = zeros(Float64, algo.n_draws, d)
    walk = zeros(Float64, algo.n_draws, d)
    lps = zeros(Float64, algo.n_draws)
    c2 = 2.38^2 / d
    cov_p = copy(init_cov)
    L_p = Matrix{Float64}(safe_cholesky(0.5 * (cov_p + cov_p'); silent=true))
    sc = 1.0
    n_acc = 0
    w_acc = 0

    for it in 1:algo.n_draws
        z = randn(c_rng, d)
        y_star = y_cur + sc * (L_p * z)
        th_star = algo.transform ? to_constrained(ps.transform, y_star) : y_star
        lj_star = algo.transform ? log_jacobian(ps.transform, y_star) : 0.0
        lp_star = all(isfinite, th_star) && isfinite(lj_star) ? logprior(ps, th_star) : -Inf
        if isfinite(lp_star)
            ll_star = pl(th_star; slot=chain_slot)
            if isfinite(ll_star)
                la = (ll_star + lp_star + lj_star) - (ll_cur + lp_cur + lj_cur)
                if log(rand(c_rng)) < la
                    th_cur = th_star
                    y_cur = y_star
                    ll_cur = ll_star
                    lp_cur = lp_star
                    lj_cur = lj_star
                    n_acc += 1
                    w_acc += 1
                end
            end
        end
        draws[it, :] = th_cur
        walk[it, :] = y_cur
        lps[it] = ll_cur + lp_cur
        if it <= algo.burnin && it % algo.adapt_interval == 0
            wrate = w_acc / algo.adapt_interval
            w_acc = 0
            if it >= 2 * algo.adapt_interval
                rs = max(1, it - 5 * algo.adapt_interval)
                sub = walk[rs:it, :]
                if size(sub, 1) > d + 1
                    scov = cov(sub)
                    scov = 0.5 * (scov + scov') + 1e-8 * I
                    L_p = Matrix{Float64}(safe_cholesky(c2 * scov; silent=true))
                end
                if wrate > 0.30
                    sc *= 1.1
                elseif wrate < 0.15
                    sc *= 0.9
                end
            end
        end
    end
    keep_start = algo.keep_burnin ? 1 : (algo.burnin + 1)
    return draws[keep_start:end, :], lps[keep_start:end], n_acc / algo.n_draws
end

function _dist_rwmh_init(prob::EstimationProblem, algo::RWMH,
                         theta_init::Vector{Float64}, init_cov::Matrix{Float64})
    ps = _prior_for_prob(prob)
    pl = PartitionedLikelihood(prob; n_slots=1)
    return (ps=ps, pl=pl, algo=algo, theta_init=theta_init, init_cov=init_cov)
end

function _dist_rwmh_worker(st, item::Tuple{UInt64,Bool})
    c_seed, perturb = item
    e0, f0, s0, d0 = st.pl.total_evals[], st.pl.failures[], st.pl.ss_solves[], st.pl.dyn_solves[]
    d_c, l_c, a_c = _rwmh_run_single_chain(
        st.ps, st.pl, st.algo, st.theta_init, st.init_cov,
        Xoshiro(c_seed), perturb, 1)
    return (d_c, l_c, a_c,
            st.pl.total_evals[] - e0, st.pl.failures[] - f0,
            st.pl.ss_solves[] - s0, st.pl.dyn_solves[] - d0)
end

function Distributions.estimate(prob::EstimationProblem, algo::RWMH;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing,
                  parallel::Symbol=:threads,
                  workers::Union{Nothing,AbstractVector{Int}}=nothing)
    backend = _resolve_parallel_backend(parallel, workers)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    use_thr_rwmh = algo.n_chains > 1 && backend !== :distributed && _should_thread()
    pl = PartitionedLikelihood(prob; n_slots=(use_thr_rwmh ? algo.n_chains : 1))
    d = length(prob.param_names)

    theta_init = copy(prob.theta0)
    init_cov = (algo.proposal_scale^2) * Matrix{Float64}(I, d, d)
    if algo.proposal === :mode
        pm = estimate_mode(prob; transform=algo.transform)
        theta_init = pm.mode
        c2 = 2.38^2 / d
        inv_H_prop = copy(pm.inv_hessian)
        if !all(isfinite, inv_H_prop)
            inv_H_prop = zeros(Float64, d, d)
            for i in 1:d
                v_i = pm.inv_hessian[i, i]
                inv_H_prop[i, i] = (isfinite(v_i) && v_i > 0.0) ? v_i : (algo.proposal_scale^2)
            end
        end
        init_cov = c2 .* inv_H_prop
        if algo.transform
            y_m = to_unconstrained(ps.transform, pm.mode)
            D_m = transform_jacobian(ps.transform, y_m)
            Dinv = Diagonal([D_m[i, i] != 0 ? 1.0 / D_m[i, i] : 1.0 for i in 1:d])
            init_cov = Matrix{Float64}(Dinv * init_cov * Dinv)
        end
    end

    local all_draws, all_lp, acc_rate
    if algo.n_chains == 1
        all_draws, all_lp, acc_rate = _rwmh_run_single_chain(
            ps, pl, algo, theta_init, init_cov, rng_eff, false, 1)
    elseif backend === :distributed
        seeds = rand(rng_eff, UInt64, algo.n_chains)
        items = Tuple{UInt64,Bool}[(seeds[c], c > 1) for c in 1:algo.n_chains]
        sid, wpids = _distributed_session_open(
            _dist_rwmh_init, (prob, algo, theta_init, init_cov), workers)
        outs = try
            _distributed_session_map(_dist_rwmh_worker, sid, items, wpids)
        finally
            _distributed_session_close(sid, wpids)
        end
        cd = Vector{Matrix{Float64}}(undef, algo.n_chains)
        cl = Vector{Vector{Float64}}(undef, algo.n_chains)
        ca = Vector{Float64}(undef, algo.n_chains)
        for c in 1:algo.n_chains
            d_c, l_c, a_c, de, df, ds, dd = outs[c]
            cd[c] = d_c
            cl[c] = l_c
            ca[c] = a_c
            Threads.atomic_add!(pl.total_evals, de)
            Threads.atomic_add!(pl.failures, df)
            Threads.atomic_add!(pl.ss_solves, ds)
            Threads.atomic_add!(pl.dyn_solves, dd)
        end
        all_draws = reduce(vcat, cd)
        all_lp = reduce(vcat, cl)
        acc_rate = mean(ca)
    else
        seeds = rand(rng_eff, UInt64, algo.n_chains)
        cd = Vector{Matrix{Float64}}(undef, algo.n_chains)
        cl = Vector{Vector{Float64}}(undef, algo.n_chains)
        ca = Vector{Float64}(undef, algo.n_chains)
        _parallel_for(algo.n_chains; max_threads=_default_qz_threads()) do c
            d_c, l_c, a_c = _rwmh_run_single_chain(
                ps, pl, algo, theta_init, init_cov, Xoshiro(seeds[c]), c > 1,
                use_thr_rwmh ? c : 1)
            cd[c] = d_c
            cl[c] = l_c
            ca[c] = a_c
        end
        all_draws = reduce(vcat, cd)
        all_lp = reduce(vcat, cl)
        acc_rate = mean(ca)
    end
    post_draws, post_lp = _post_burnin_slice(all_draws, all_lp, algo.n_chains,
                                             algo.burnin, algo.keep_burnin)
    log_ml = _geweke_mhm(post_draws, post_lp)
    rwmh_manifest = capture_manifest(; seed=seed, rng=rng_eff, data=prob.data, spec=prob.model,
        settings=Dict{String,Any}(
            "method" => "rwmh",
            "n_draws" => algo.n_draws,
            "burnin" => algo.burnin,
            "n_chains" => algo.n_chains,
            "keep_burnin" => algo.keep_burnin,
            "proposal" => String(algo.proposal),
            "proposal_scale" => algo.proposal_scale,
            "adapt_interval" => algo.adapt_interval,
            "transform" => algo.transform,
        ))
    return _build_prob_bayes_result(prob, all_draws, all_lp, log_ml, :rwmh,
                                    acc_rate, Float64[], Float64[], pl;
                                    n_chains=algo.n_chains, manifest=rwmh_manifest,
                                    post_draws=post_draws, post_log_post=post_lp)
end

function _smc2_economy_build_blocks(proposal_cov::Matrix{Float64},
                                    prob::EstimationProblem,
                                    n_blocks::Int,
                                    rng::AbstractRNG)
    n_params = size(proposal_cov, 1)
    strat, fixed_blks = _prob_smc_partition_blocks(prob, n_blocks)
    blocks = if strat === :partitioned && fixed_blks !== nothing
        fixed_blks
    else
        B = min(n_blocks, n_params)
        perm = randperm(rng, n_params)
        ranges = _chunk_ranges(n_params, B)
        Vector{Int}[perm[ranges[b]] for b in 1:B]
    end
    B = length(blocks)
    block_Ls = Vector{LowerTriangular{Float64,Matrix{Float64}}}(undef, B)
    for b in 1:B
        I_b = blocks[b]
        if B == 1 || length(I_b) == n_params
            block_Ls[b] = safe_cholesky(Hermitian(0.5 * (proposal_cov + proposal_cov')); silent=true)
        else
            I_neg = setdiff(1:n_params, I_b)
            S_bb = proposal_cov[I_b, I_b]
            S_bn = proposal_cov[I_b, I_neg]
            S_nn = 0.5 * (proposal_cov[I_neg, I_neg] + proposal_cov[I_neg, I_neg]')
            C_nn = cholesky(Hermitian(S_nn); check=false)
            S_cond = if issuccess(C_nn)
                S_bb - S_bn * (C_nn \ S_bn')
            else
                S_bb - S_bn * (robust_inv(Hermitian(S_nn)) * S_bn')
            end
            S_cond = 0.5 * (S_cond + S_cond')
            block_Ls[b] = safe_cholesky(Hermitian(S_cond); silent=true)
        end
    end
    return blocks, block_Ls
end

function _smc2_eval_pf_at_theta(prob::EstimationProblem, pl::PartitionedLikelihood,
                                th::AbstractVector{Float64}, ws::PFWorkspace{Float64},
                                pf_rng::AbstractRNG, w::Int)
    pnames = prob.param_names
    d = length(pnames)
    T_obs = size(prob.data, 2)
    part = prob.partition
    Threads.atomic_add!(pl.total_evals, 1)
    pdict = Dict{Symbol,Float64}(pnames[i] => th[i] for i in 1:d)
    ss_key = Float64[th[i] for i in part.ss_idx]
    dyn_key = Float64[th[i] for i in vcat(part.ss_idx, part.dyn_idx)]
    c = _pl_worker_cache(pl, w)
    try
        local sol
        econ_eff = prob.model

        if prob.model isa Economy
            econ_eff = _economy_with_params(prob.model, pdict)
            ce_eff = _ensure_compiled(econ_eff)

            cached_ss = (c.last_ss !== nothing && c.last_ss_key == ss_key) ? c.last_ss : nothing
            cached_sol = (c.last_sol !== nothing && c.last_dyn_key == dyn_key) ? c.last_sol : nothing
            cached_unit = c.last_unit_impact

            if cached_sol !== nothing && cached_sol isa DSGESolution && !isempty(part.shock_idx) &&
               cached_unit !== nothing
                _, L_eps = shock_covariance(econ_eff; θ_free=ce_eff.param_values[1:length(ce_eff.partition.free_params)])
                impact_new = isempty(L_eps) ? cached_unit : Matrix{Float64}(cached_unit * L_eps)
                sol = DSGESolution{Float64}(
                    cached_sol.G1, impact_new, cached_sol.C_sol, cached_sol.eu,
                    cached_sol.method, cached_sol.eigenvalues, cached_sol.spec,
                    cached_sol.linear)
            elseif cached_sol !== nothing && isempty(part.shock_idx)
                sol = cached_sol
            else
                ss_obj = if cached_ss !== nothing
                    EconomySteadyState{Float64}(
                        cached_ss.values, cached_ss.original,
                        copy(ce_eff.param_values[1:length(ce_eff.partition.free_params)]),
                        cached_ss.residual_norm, cached_ss.converged, econ_eff)
                else
                    Threads.atomic_add!(pl.ss_solves, 1)
                    guess = c.last_ss isa EconomySteadyState ? c.last_ss.values : nothing
                    steady_state(econ_eff; initial_guess=guess)
                end
                Threads.atomic_add!(pl.dyn_solves, 1)
                sol = _with_silent_determinacy() do
                    solve(econ_eff, prob.solver; ss=ss_obj)
                end
                if (sol isa DSGESolution || sol isa PerturbationSolution) && !is_determined(sol)
                    Threads.atomic_add!(pl.failures, 1)
                    return -Inf
                end
                unit_imp = nothing
                if sol isa DSGESolution && !isempty(part.shock_idx)
                    L_eps = sol.spec.shock_L
                    ne_s = size(sol.impact, 2)
                    if ne_s == 0 || L_eps === nothing
                        unit_imp = Matrix{Float64}(sol.impact)
                    elseif size(L_eps) == (ne_s, ne_s)
                        Lf = lu(L_eps; check=false)
                        if issuccess(Lf)
                            dU = abs.(diag(Lf.U))
                            dmax = maximum(dU; init=0.0)
                            dmin = minimum(dU; init=0.0)
                            if dmax > 0.0 && dmin > 1e-10 * dmax
                                unit_imp = Matrix{Float64}(sol.impact / Lf)
                            end
                        end
                    end
                end
                c.last_ss_key = copy(ss_key)
                c.last_ss = ss_obj
                c.last_dyn_key = copy(dyn_key)
                c.last_sol = sol
                c.last_unit_impact = unit_imp
            end
        elseif prob.model isa _CompiledSpec
            dyn_key_sp = Float64[th[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
            if c.last_sol !== nothing && c.last_dyn_key == dyn_key_sp
                sol = c.last_sol
            else
                Threads.atomic_add!(pl.ss_solves, 1)
                Threads.atomic_add!(pl.dyn_solves, 1)
                npv = copy(prob.model.param_values)
                for (i, pn) in enumerate(pnames)
                    haskey(npv, pn) && (npv[pn] = th[i])
                end
                ns_raw = _respec(prob.model, npv)
                guess = (c.last_ss isa Vector{Float64} && length(c.last_ss) == ns_raw.n_endog) ?
                        c.last_ss : nothing
                ns = if guess !== nothing
                    try
                        compute_steady_state(ns_raw; initial_guess=guess)
                    catch e_ss
                        (_benign_solve_error(e_ss) || e_ss isa DomainError || e_ss isa SpecificationError) || rethrow(e_ss)
                        compute_steady_state(ns_raw)
                    end
                else
                    compute_steady_state(ns_raw)
                end
                sol = _solve_compiled_spec_with_solver(ns, prob.solver; threaded=false)
                if !isempty(ns.steady_state) && all(isfinite, ns.steady_state)
                    c.last_ss = copy(ns.steady_state)
                end
                c.last_dyn_key = copy(dyn_key_sp)
                c.last_sol = sol
            end
        else
            Threads.atomic_add!(pl.failures, 1)
            return -Inf
        end

        if (sol isa DSGESolution || sol isa PerturbationSolution || sol isa ProjectionSolution) && !is_determined(sol)
            Threads.atomic_add!(pl.failures, 1)
            return -Inf
        end

        pdict_obs = prob.model isa _CompiledSpec ?
            merge(Dict{Symbol,Float64}(prob.model.param_values), pdict) : pdict
        comp = compile_observation(prob.observation, sol, pdict_obs;
                                   T_obs=T_obs, econ=(econ_eff isa Economy ? econ_eff : nothing),
                                   data=prob.data)
        data_eff = comp.trend_mat === nothing ? prob.data : Matrix{Float64}(prob.data .- comp.trend_mat)
        n_e_sol = (sol isa PerturbationSolution || sol isa ProjectionSolution) ? length(sol.steady_state) : 0
        pf_ss = if sol isa PerturbationSolution && n_e_sol > 0 &&
                   size(comp.Z, 2) >= n_e_sol && size(comp.Z, 2) % n_e_sol == 0
            _build_nonlinear_state_space(sol, Matrix{Float64}(comp.Z),
                                         Vector{Float64}(comp.d), Matrix{Float64}(comp.H))
        elseif sol isa ProjectionSolution && n_e_sol > 0 &&
               size(comp.Z, 2) >= n_e_sol && size(comp.Z, 2) % n_e_sol == 0
            n_lag_b = div(size(comp.Z, 2), n_e_sol)
            d_proj = Vector{Float64}(comp.d) .-
                     Matrix{Float64}(comp.Z) * repeat(Vector{Float64}(sol.steady_state), n_lag_b)
            _build_projection_state_space(sol, Matrix{Float64}(comp.Z),
                                          d_proj, Matrix{Float64}(comp.H))
        else
            comp.state_space
        end
        ll = _bootstrap_particle_filter!(ws, pf_ss, data_eff, T_obs; rng=pf_rng)
        if isfinite(ll)
            return ll
        else
            Threads.atomic_add!(pl.failures, 1)
            return -Inf
        end
    catch e
        if _benign_solve_error(e) || e isa DomainError || e isa SpecificationError
            Threads.atomic_add!(pl.failures, 1)
            return -Inf
        end
        rethrow(e)
    end
end

function _dist_smc2_init(prob::EstimationProblem, algo::SMC2, pf_dims::NamedTuple)
    ps = _prior_for_prob(prob)
    pl = PartitionedLikelihood(prob; n_slots=1)
    ws = _allocate_pf_workspace(Float64, pf_dims.n_states, pf_dims.n_obs,
                                pf_dims.n_shocks, pf_dims.N_x;
                                nv=pf_dims.nv, nx=pf_dims.nx, order=pf_dims.order,
                                T_obs=0, proj_nx=pf_dims.proj_nx,
                                proj_n_basis=pf_dims.proj_n_basis,
                                proj_max_degree=pf_dims.proj_max_deg,
                                proj_n_vars=pf_dims.proj_n_vars,
                                compressed=true)
    screen_ws = algo.delayed_acceptance ?
        _allocate_pf_workspace(Float64, pf_dims.n_states, pf_dims.n_obs,
                               pf_dims.n_shocks, pf_dims.n_screen;
                               nv=pf_dims.nv, nx=pf_dims.nx, order=pf_dims.order,
                               T_obs=0, proj_nx=pf_dims.proj_nx,
                               proj_n_basis=pf_dims.proj_n_basis,
                               proj_max_degree=pf_dims.proj_max_deg,
                               proj_n_vars=pf_dims.proj_n_vars,
                               compressed=true) : nothing
    return (prob=prob, ps=ps, pl=pl, ws=ws, screen_ws=screen_ws, da=algo.delayed_acceptance)
end

function _dist_smc2_init_chunk(st, item)
    theta_chunk, init_seeds_chunk, screen_seeds_chunk = item
    m = size(theta_chunk, 2)
    e0, f0, s0, d0 = st.pl.total_evals[], st.pl.failures[], st.pl.ss_solves[], st.pl.dyn_solves[]
    lls = Vector{Float64}(undef, m)
    lcs = st.da ? Vector{Float64}(undef, m) : Float64[]
    for loc in 1:m
        th_j = Vector{Float64}(@view theta_chunk[:, loc])
        lls[loc] = _smc2_eval_pf_at_theta(st.prob, st.pl, th_j, st.ws, Xoshiro(init_seeds_chunk[loc]), 1)
        if st.da
            lcs[loc] = _smc2_eval_pf_at_theta(st.prob, st.pl, th_j, st.screen_ws, Xoshiro(screen_seeds_chunk[loc]), 1)
        end
    end
    return (lls, lcs,
            st.pl.total_evals[] - e0, st.pl.failures[] - f0,
            st.pl.ss_solves[] - s0, st.pl.dyn_solves[] - d0)
end

function _dist_smc2_mutate_chunk(st, item)
    phi_cur, c_sc_val, n_mh, blocks, block_Ls,
        theta_chunk, ll_chunk, lp_chunk, lc_chunk, mut_seeds_chunk = item
    m = size(theta_chunk, 2)
    B = length(blocks)
    da = st.da
    ps = st.ps
    e0, f0, s0, d0 = st.pl.total_evals[], st.pl.failures[], st.pl.ss_solves[], st.pl.dyn_solves[]
    th_out = copy(theta_chunk)
    ll_out = copy(ll_chunk)
    lp_out = copy(lp_chunk)
    lc_out = da ? copy(lc_chunk) : Float64[]
    acc_out = zeros(Int, m)

    for loc in 1:m
        j_rng = Xoshiro(mut_seeds_chunk[loc])
        th_cur = Vector{Float64}(@view th_out[:, loc])
        ll_cur = ll_out[loc]
        lp_cur = lp_out[loc]
        lc_cur = da ? lc_out[loc] : -Inf
        n_acc_j = 0

        for _ in 1:n_mh
            for b in 1:B
                I_b = blocks[b]
                L_b = block_Ls[b]
                th_prop = copy(th_cur)
                z_b = randn(j_rng, length(I_b))
                step_b = c_sc_val .* (L_b * z_b)
                for (ii, idx) in enumerate(I_b)
                    th_prop[idx] += step_b[ii]
                end
                lp_prop = logprior(ps, th_prop)
                isfinite(lp_prop) || continue

                if da && isfinite(lc_cur)
                    lc_prop = _smc2_eval_pf_at_theta(st.prob, st.pl, th_prop, st.screen_ws, j_rng, 1)
                    isfinite(lc_prop) || continue
                    log_a1 = phi_cur * (lc_prop - lc_cur) + (lp_prop - lp_cur)
                    log(rand(j_rng)) < log_a1 || continue
                    ll_prop = _smc2_eval_pf_at_theta(st.prob, st.pl, th_prop, st.ws, j_rng, 1)
                    isfinite(ll_prop) || continue
                    log_a2 = isfinite(ll_cur) ? phi_cur * ((ll_prop - ll_cur) - (lc_prop - lc_cur)) : Inf
                    if log(rand(j_rng)) < log_a2
                        th_cur = th_prop; ll_cur = ll_prop; lp_cur = lp_prop; lc_cur = lc_prop
                        n_acc_j += 1
                    end
                else
                    ll_prop = _smc2_eval_pf_at_theta(st.prob, st.pl, th_prop, st.ws, j_rng, 1)
                    isfinite(ll_prop) || continue
                    log_a = isfinite(ll_cur) ? (phi_cur * (ll_prop - ll_cur) + (lp_prop - lp_cur)) : Inf
                    if log(rand(j_rng)) < log_a
                        th_cur = th_prop; ll_cur = ll_prop; lp_cur = lp_prop
                        if da
                            lc_cur = _smc2_eval_pf_at_theta(st.prob, st.pl, th_prop, st.screen_ws, j_rng, 1)
                        end
                        n_acc_j += 1
                    end
                end
            end
        end
        th_out[:, loc] .= th_cur
        ll_out[loc] = ll_cur
        lp_out[loc] = lp_cur
        da && (lc_out[loc] = lc_cur)
        acc_out[loc] = n_acc_j
    end
    return (th_out, ll_out, lp_out, lc_out, acc_out,
            st.pl.total_evals[] - e0, st.pl.failures[] - f0,
            st.pl.ss_solves[] - s0, st.pl.dyn_solves[] - d0)
end

function _estimate_economy_smc2(prob::EstimationProblem, algo::SMC2,
                                sol0, comp0, rng::AbstractRNG;
                                backend::Symbol=:threads,
                                workers::Union{Nothing,AbstractVector{Int}}=nothing,
                                seed::Union{Nothing,Integer}=nothing)
    ps = _prior_for_prob(prob)
    pnames = prob.param_names
    d = length(pnames)
    N = algo.n_smc
    N_x = algo.n_particles
    n_obs, T_obs = size(prob.data)

    use_dist = backend === :distributed
    n_workers = (!use_dist && _should_thread()) ? max(min(_default_qz_threads(), max(N, 1)), 1) : 1
    pl = PartitionedLikelihood(prob; n_slots=n_workers)

    # Size PF workspace from baseline solution sol0 / comp0 (preserving observation lag blocks; #1130)
    n_states_pf = if sol0 isa PerturbationSolution || sol0 isa ProjectionSolution
        n_e0 = length(sol0.steady_state)
        (n_e0 > 0 && size(comp0.Z, 2) >= n_e0 && size(comp0.Z, 2) % n_e0 == 0) ?
            size(comp0.Z, 2) : size(comp0.G1, 1)
    else
        size(comp0.G1, 1)
    end
    n_shocks_pf = if sol0 isa PerturbationSolution
        size(sol0.eta, 2)
    elseif sol0 isa ProjectionSolution
        size(sol0.impact, 2)
    else
        size(comp0.impact, 2)
    end
    pf_nx = sol0 isa PerturbationSolution ? length(sol0.state_indices) : 0
    pf_nv = sol0 isa PerturbationSolution ? pf_nx + n_shocks_pf : 0
    pf_order = sol0 isa PerturbationSolution ? sol0.order : 1
    pf_proj_nx = sol0 isa ProjectionSolution ? length(sol0.state_indices) : 0
    pf_proj_n_basis = sol0 isa ProjectionSolution ? sol0.n_basis : 0
    pf_proj_max_deg = sol0 isa ProjectionSolution ? maximum(sol0.multi_indices) : 0
    pf_proj_n_vars = sol0 isa ProjectionSolution ? length(sol0.steady_state) : 0

    da = algo.delayed_acceptance
    n_screen_eff = algo.n_screen === nothing ? max(min(div(N_x, 5), 50), 10) : algo.n_screen

    pf_dims = (n_states=n_states_pf, n_obs=n_obs, n_shocks=n_shocks_pf,
               N_x=N_x, n_screen=n_screen_eff, nv=pf_nv, nx=pf_nx, order=pf_order,
               T_obs=0, proj_nx=pf_proj_nx, proj_n_basis=pf_proj_n_basis,
               proj_max_deg=pf_proj_max_deg, proj_n_vars=pf_proj_n_vars)

    pool = use_dist ? PFWorkspace{Float64}[] :
           [_allocate_pf_workspace(Float64, n_states_pf, n_obs, n_shocks_pf, N_x;
                                   nv=pf_nv, nx=pf_nx, order=pf_order, T_obs=0,
                                   proj_nx=pf_proj_nx, proj_n_basis=pf_proj_n_basis,
                                   proj_max_degree=pf_proj_max_deg,
                                   proj_n_vars=pf_proj_n_vars,
                                   compressed=true)
            for _ in 1:n_workers]

    screen_pool = (!use_dist && da) ?
                  [_allocate_pf_workspace(Float64, n_states_pf, n_obs, n_shocks_pf, n_screen_eff;
                                          nv=pf_nv, nx=pf_nx, order=pf_order, T_obs=0,
                                          proj_nx=pf_proj_nx, proj_n_basis=pf_proj_n_basis,
                                          proj_max_degree=pf_proj_max_deg,
                                          proj_n_vars=pf_proj_n_vars,
                                          compressed=true)
                   for _ in 1:n_workers] : PFWorkspace{Float64}[]

    sid_opt = UInt64(0)
    wpids = Int[]
    if use_dist
        sid_opt, wpids = _distributed_session_open(_dist_smc2_init, (prob, algo, pf_dims), workers)
    end

    try
        # Initialize particles from PriorSpec
        theta_particles = Matrix{Float64}(undef, d, N)
        log_priors = Vector{Float64}(undef, N)
        for j in 1:N
            th_j = sample_prior(rng, ps)
            theta_particles[:, j] .= th_j
            log_priors[j] = logprior(ps, th_j)
        end
        log_weights = fill(-log(Float64(N)), N)
        log_likelihoods = fill(-Inf, N)
        ll_cheap = fill(-Inf, N)

        init_seeds = UInt64[hash((j, rand(rng, UInt64))) for j in 1:N]
        screen_seeds = da ? UInt64[hash((j, UInt64(0xDA), rand(rng, UInt64))) for j in 1:N] : UInt64[]
        if use_dist
            ranges = _chunk_ranges(N, min(max(length(wpids), 1), N))
            items = Any[
                (Matrix{Float64}(theta_particles[:, r]),
                 Vector{UInt64}(init_seeds[r]),
                 da ? Vector{UInt64}(screen_seeds[r]) : UInt64[])
                for r in ranges
            ]
            outs = _distributed_session_map(_dist_smc2_init_chunk, sid_opt, items, wpids)
            for (r, out) in zip(ranges, outs)
                lls_k, lcs_k, de, df, ds, dd = out
                log_likelihoods[r] .= lls_k
                da && (ll_cheap[r] .= lcs_k)
                Threads.atomic_add!(pl.total_evals, de)
                Threads.atomic_add!(pl.failures, df)
                Threads.atomic_add!(pl.ss_solves, ds)
                Threads.atomic_add!(pl.dyn_solves, dd)
            end
        else
            _with_single_blas_thread() do
                _parallel_for_worksteal(N; n_workers=n_workers) do j, w
                    th_j = Vector{Float64}(@view theta_particles[:, j])
                    log_likelihoods[j] = _smc2_eval_pf_at_theta(prob, pl, th_j, pool[w], Xoshiro(init_seeds[j]), w)
                    if da
                        ll_cheap[j] = _smc2_eval_pf_at_theta(prob, pl, th_j, screen_pool[w], Xoshiro(screen_seeds[j]), w)
                    end
                end
            end
        end
        if all(!isfinite, log_likelihoods)
            throw(ConvergenceError(
                "estimate(prob, SMC2()): initialization failed because all $N prior particles produced -Inf log-likelihood.";
                iters=0))
        end

        phi_sched = Float64[0.0]
        ess_hist = Float64[]
        acc_rates = Float64[]
        log_ml = 0.0
        c_scale = 2.38 / sqrt(Float64(max(d, 1)))
        prop_cov = Matrix{Float64}(I, d, d)

        weights_norm = fill(1.0 / N, N)
        ancestors = collect(1:N)
        cumweights = zeros(Float64, N)
        phi = 0.0
        stage = 0
        min_step = algo.min_dphi

        while phi < 1.0
            stage += 1
            all(!isfinite, log_likelihoods) && throw(ConvergenceError(
                "estimate(prob, SMC2()): all particles became non-finite at stage $stage.";
                iters=stage, max_iter=algo.max_stages))

            phi_new = _adaptive_tempering(log_likelihoods, log_weights, phi, algo.ess_target, N)
            _check_tempering_progress(stage, algo.max_stages, phi, phi_new, min_step)
            delta_phi = phi_new - phi

            inc_log_w = Float64[_safe_temper_inc(delta_phi, log_likelihoods[j]) for j in 1:N]
            lse_before = _logsumexp(log_weights)
            log_weights .+= inc_log_w
            lse_after = _logsumexp(log_weights)
            log_ml += lse_after - lse_before

            _normalize_log_weights!(weights_norm, log_weights)
            ess = _effective_sample_size(weights_norm)
            push!(ess_hist, ess)

            if ess < algo.ess_target * N
                _systematic_resample!(ancestors, weights_norm, cumweights, N, rng)
                theta_particles .= theta_particles[:, ancestors]
                log_likelihoods .= log_likelihoods[ancestors]
                log_priors .= log_priors[ancestors]
                da && (ll_cheap .= ll_cheap[ancestors])
                fill!(log_weights, -log(Float64(N)))
                fill!(weights_norm, 1.0 / N)
            end

            # Compute weighted empirical covariance of θ particles for block proposals
            mu_p = zeros(Float64, d)
            @inbounds for j in 1:N
                wj = weights_norm[j]
                for i in 1:d
                    mu_p[i] += wj * theta_particles[i, j]
                end
            end
            fill!(prop_cov, 0.0)
            @inbounds for j in 1:N
                wj = weights_norm[j]
                for p_i in 1:d
                    dp_i = theta_particles[p_i, j] - mu_p[p_i]
                    for q_i in 1:d
                        prop_cov[p_i, q_i] += wj * dp_i * (theta_particles[q_i, j] - mu_p[q_i])
                    end
                end
            end
            @inbounds for j in 1:d, i in 1:(j - 1)
                avg = 0.5 * (prop_cov[i, j] + prop_cov[j, i])
                prop_cov[i, j] = avg
                prop_cov[j, i] = avg
            end
            @inbounds for i in 1:d
                prop_cov[i, i] < 1e-10 && (prop_cov[i, i] = 1e-10)
            end
            blocks, block_Ls = _smc2_economy_build_blocks(prop_cov, prob, algo.n_blocks, rng)
            B = length(blocks)

            mut_seeds = UInt64[hash((stage, j, rand(rng, UInt64))) for j in 1:N]
            acc_counts = zeros(Int, N)
            n_mh = algo.n_mh_steps
            c_sc_val = c_scale
            phi_cur = phi_new
            tp_ref = theta_particles
            ll_ref = log_likelihoods
            lp_ref = log_priors
            lc_ref = ll_cheap

            if use_dist
                ranges = _chunk_ranges(N, min(max(length(wpids), 1), N))
                items = Any[
                    (phi_cur, c_sc_val, n_mh, blocks, block_Ls,
                     Matrix{Float64}(tp_ref[:, r]),
                     Vector{Float64}(ll_ref[r]),
                     Vector{Float64}(lp_ref[r]),
                     da ? Vector{Float64}(lc_ref[r]) : Float64[],
                     Vector{UInt64}(mut_seeds[r]))
                    for r in ranges
                ]
                outs = _distributed_session_map(_dist_smc2_mutate_chunk, sid_opt, items, wpids)
                for (r, out) in zip(ranges, outs)
                    th_k, ll_k, lp_k, lc_k, acc_k, de, df, ds, dd = out
                    tp_ref[:, r] .= th_k
                    ll_ref[r] .= ll_k
                    lp_ref[r] .= lp_k
                    da && (lc_ref[r] .= lc_k)
                    acc_counts[r] .= acc_k
                    Threads.atomic_add!(pl.total_evals, de)
                    Threads.atomic_add!(pl.failures, df)
                    Threads.atomic_add!(pl.ss_solves, ds)
                    Threads.atomic_add!(pl.dyn_solves, dd)
                end
            else
                _with_single_blas_thread() do
                    _parallel_for_worksteal(N; n_workers=n_workers) do j, w
                        j_rng = Xoshiro(mut_seeds[j])
                        ws_w = pool[w]
                        th_cur = Vector{Float64}(@view tp_ref[:, j])
                        ll_cur = ll_ref[j]
                        lp_cur = lp_ref[j]
                        lc_cur = da ? lc_ref[j] : -Inf
                        n_acc_j = 0

                        for _ in 1:n_mh
                            for b in 1:B
                                I_b = blocks[b]
                                L_b = block_Ls[b]
                                th_prop = copy(th_cur)
                                z_b = randn(j_rng, length(I_b))
                                step_b = c_sc_val .* (L_b * z_b)
                                for (ii, idx) in enumerate(I_b)
                                    th_prop[idx] += step_b[ii]
                                end
                                lp_prop = logprior(ps, th_prop)
                                isfinite(lp_prop) || continue

                                if da && isfinite(lc_cur)
                                    lc_prop = _smc2_eval_pf_at_theta(prob, pl, th_prop, screen_pool[w], j_rng, w)
                                    isfinite(lc_prop) || continue
                                    log_a1 = phi_cur * (lc_prop - lc_cur) + (lp_prop - lp_cur)
                                    log(rand(j_rng)) < log_a1 || continue
                                    ll_prop = _smc2_eval_pf_at_theta(prob, pl, th_prop, ws_w, j_rng, w)
                                    isfinite(ll_prop) || continue
                                    log_a2 = isfinite(ll_cur) ? phi_cur * ((ll_prop - ll_cur) - (lc_prop - lc_cur)) : Inf
                                    if log(rand(j_rng)) < log_a2
                                        th_cur = th_prop; ll_cur = ll_prop; lp_cur = lp_prop; lc_cur = lc_prop
                                        n_acc_j += 1
                                    end
                                else
                                    ll_prop = _smc2_eval_pf_at_theta(prob, pl, th_prop, ws_w, j_rng, w)
                                    isfinite(ll_prop) || continue
                                    log_a = isfinite(ll_cur) ? (phi_cur * (ll_prop - ll_cur) + (lp_prop - lp_cur)) : Inf
                                    if log(rand(j_rng)) < log_a
                                        th_cur = th_prop; ll_cur = ll_prop; lp_cur = lp_prop
                                        if da
                                            lc_cur = _smc2_eval_pf_at_theta(prob, pl, th_prop, screen_pool[w], j_rng, w)
                                        end
                                        n_acc_j += 1
                                    end
                                end
                            end
                        end
                        tp_ref[:, j] .= th_cur
                        ll_ref[j] = ll_cur
                        lp_ref[j] = lp_cur
                        da && (lc_ref[j] = lc_cur)
                        acc_counts[j] = n_acc_j
                    end
                end
            end

            stage_acc = sum(acc_counts) / Float64(N * n_mh * B)
            push!(acc_rates, stage_acc)
            c_scale = clamp(c_scale * (0.95 + 0.10 / (1.0 + exp(-16.0 * (stage_acc - 0.25)))), 0.05, 5.0)
            phi = phi_new
            push!(phi_sched, phi)
        end

        # Terminal systematic resample so returned SMC² particles are unweighted draws
        # from the full target posterior even when the final stage did not resample (A13)
        _normalize_log_weights!(weights_norm, log_weights)
        ess_term = _effective_sample_size(weights_norm)
        if ess_term < N * (1.0 - 1e-8)
            _systematic_resample!(ancestors, weights_norm, cumweights, N, rng)
            theta_particles .= theta_particles[:, ancestors]
            log_likelihoods .= log_likelihoods[ancestors]
            log_priors .= log_priors[ancestors]
            da && (ll_cheap .= ll_cheap[ancestors])
            fill!(log_weights, -log(Float64(N)))
            fill!(weights_norm, 1.0 / N)
        end

        draws = Matrix{Float64}(theta_particles')
        log_post = log_likelihoods .+ log_priors
        acc_final = isempty(acc_rates) ? 0.0 : last(acc_rates)
        smc2_manifest = capture_manifest(; seed=seed, rng=rng, data=prob.data, spec=prob.model,
            settings=Dict{String,Any}(
                "method" => "smc2",
                "n_smc" => algo.n_smc,
                "n_particles" => algo.n_particles,
                "n_mh_steps" => algo.n_mh_steps,
                "ess_target" => algo.ess_target,
                "n_blocks" => algo.n_blocks,
                "delayed_acceptance" => algo.delayed_acceptance,
                "n_screen" => algo.n_screen,
                "max_stages" => algo.max_stages,
                "min_dphi" => algo.min_dphi,
            ))
        return _build_prob_bayes_result(prob, draws, log_post, log_ml, :smc2,
                                        acc_final, ess_hist, phi_sched, pl;
                                        manifest=smc2_manifest)
    finally
        use_dist && _distributed_session_close(sid_opt, wpids)
    end
end

function Distributions.estimate(prob::EstimationProblem, algo::SMC2;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing,
                  parallel::Symbol=:threads,
                  workers::Union{Nothing,AbstractVector{Int}}=nothing)
    backend = _resolve_parallel_backend(parallel, workers)
    rng_eff = _resolve_repro_rng(rng, seed)
    _prior_for_prob(prob)
    # Require strictly positive measurement error on SMC2 particle filter (#1000)
    _, sol0, comp0 = _solve_problem_at_theta(prob, prob.theta0)
    if all(iszero, comp0.H) || !isposdef(Symmetric(Matrix{Float64}(comp0.H)))
        throw(ArgumentError(
            "estimate(prob, SMC2()): particle filter requires strictly positive-definite H (measurement error) even when n_obs <= n_exog."))
    end
    # Direct SMC² keeping full ObservationModel (Z, d, off-diag H, trends), PriorSpec
    # (including JointPrior), Projection/Perturbation solvers, and reproducibility manifest (A13)
    if (prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)) ||
       (prob.model isa _CompiledSpec && !_spec_has_household(prob.model))
        return _estimate_economy_smc2(prob, algo, sol0, comp0, rng_eff;
                                      backend=backend, workers=workers, seed=seed)
    end
    throw(SpecificationError(
        "estimate(prob, SMC2()): SMC² requires a flat RA Economy or non-HA _CompiledSpec.";
        context="estimate"))
end

function _estimate_economy_dsgevar(prob::EstimationProblem, algo::DSGEVAR,
                                   Y_Tn::Matrix{Float64}, ps::PriorSpec{Float64},
                                   rng::AbstractRNG, seed)
    p = algo.p
    T_raw, n = size(Y_Tn)
    T_raw > p + 1 || throw(ArgumentError("Not enough observations (T=$T_raw) for p=$p lags"))
    T_eff = T_raw - p
    k = algo.include_intercept ? 1 + n * p : n * p
    lmin = Float64(n + k + 1) / Float64(T_eff)

    dp = _prior_spec_to_base_dsge_prior(ps)
    has_joint = has_joint_priors(ps)
    pnames = dp.param_names
    d = length(pnames)
    part = prob.partition
    obs_names_str = string.(prob.observation.obs_names)
    Y_eff, X, _, XtY, XtX, _ = _dsgevar_data_stats(Float64, Y_Tn, p, n, algo.include_intercept)

    # Lock-free per-task _PartitionCache reusing _economy_with_params & warm-started SS (#1067, A14)
    main_cache = _PartitionCache()
    owner_task = current_task()
    tls_key = gensym(:_econ_dsgevar_cache)
    function _get_cache()
        if current_task() === owner_task
            return main_cache
        end
        tls = task_local_storage()
        c = get(tls, tls_key, nothing)
        if c === nothing
            c = _PartitionCache()
            tls[tls_key] = c
        end
        return c::_PartitionCache
    end

    function _solve_abcd_econ(th::AbstractVector)
        th_f = Float64[Float64(x) for x in th]
        pdict = Dict{Symbol,Float64}(pnames[i] => th_f[i] for i in 1:d)
        c = _get_cache()
        try
            local sol
            econ_eff = prob.model
            shk_names_override = nothing

            if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
                ss_key = Float64[th_f[i] for i in part.ss_idx]
                dyn_key = Float64[th_f[i] for i in vcat(part.ss_idx, part.dyn_idx)]
                econ_eff = _economy_with_params(prob.model, pdict)
                ce_eff = _ensure_compiled(econ_eff)

                cached_ss = (c.last_ss !== nothing && c.last_ss_key == ss_key) ? c.last_ss : nothing
                cached_sol = (c.last_sol !== nothing && c.last_dyn_key == dyn_key) ? c.last_sol : nothing
                cached_unit = c.last_unit_impact

                if cached_sol !== nothing && cached_sol isa DSGESolution && !isempty(part.shock_idx) &&
                   cached_unit !== nothing
                    _, L_eps = shock_covariance(econ_eff; θ_free=ce_eff.param_values[1:length(ce_eff.partition.free_params)])
                    impact_new = isempty(L_eps) ? cached_unit : Matrix{Float64}(cached_unit * L_eps)
                    sol = DSGESolution{Float64}(
                        cached_sol.G1, impact_new, cached_sol.C_sol, cached_sol.eu,
                        cached_sol.method, cached_sol.eigenvalues, cached_sol.spec,
                        cached_sol.linear)
                elseif cached_sol !== nothing && isempty(part.shock_idx)
                    sol = cached_sol
                else
                    ss_obj = if cached_ss !== nothing
                        EconomySteadyState{Float64}(
                            cached_ss.values, cached_ss.original,
                            copy(ce_eff.param_values[1:length(ce_eff.partition.free_params)]),
                            cached_ss.residual_norm, cached_ss.converged, econ_eff)
                    else
                        guess = c.last_ss isa EconomySteadyState ? c.last_ss.values : nothing
                        steady_state(econ_eff; initial_guess=guess)
                    end
                    sol = solve(econ_eff, prob.solver; ss=ss_obj)
                    if (sol isa DSGESolution || sol isa StickyInfoSolution ||
                        sol isa GERISolution || sol isa DispersedInfoSolution) && !is_determined(sol)
                        return nothing
                    end
                    unit_imp = nothing
                    if sol isa DSGESolution && !isempty(part.shock_idx)
                        L_eps = sol.spec.shock_L
                        ne_s = size(sol.impact, 2)
                        if ne_s == 0 || L_eps === nothing
                            unit_imp = Matrix{Float64}(sol.impact)
                        elseif size(L_eps) == (ne_s, ne_s)
                            Lf = lu(L_eps; check=false)
                            if issuccess(Lf)
                                dU = abs.(diag(Lf.U))
                                dmax = maximum(dU; init=0.0)
                                dmin = minimum(dU; init=0.0)
                                if dmax > 0.0 && dmin > 1e-10 * dmax
                                    unit_imp = Matrix{Float64}(sol.impact / Lf)
                                end
                            end
                        end
                    end
                    c.last_ss_key = copy(ss_key)
                    c.last_ss = ss_obj
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                    c.last_unit_impact = unit_imp
                end
                shk_names_override = string.(ce_eff.exog)

            elseif prob.model isa Economy
                # Multi-block / HA Economy: sample deep structural parameters θ | Y, λ (A14)
                ss_key = Float64[th_f[i] for i in part.ss_idx]
                dyn_key = Float64[th_f[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
                econ_eff = _economy_with_params(prob.model, pdict)
                if c.last_sol !== nothing && c.last_dyn_key == dyn_key
                    sol = c.last_sol
                else
                    ss_obj = if c.last_ss !== nothing && c.last_ss_key == ss_key
                        c.last_ss
                    else
                        steady_state(econ_eff; params=pdict)
                    end
                    sol = solve(econ_eff, prob.solver; ss=ss_obj, params=pdict)
                    c.last_ss_key = copy(ss_key)
                    c.last_ss = ss_obj
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                end

            elseif prob.model isa RationalInattentionProblem
                # Rational Inattention problem: sample θ (capacity/omega/structural) | Y, λ (A14)
                dyn_key = Float64[th_f[i] for i in part.dyn_idx]
                if c.last_sol !== nothing && c.last_dyn_key == dyn_key
                    sol = c.last_sol
                else
                    rp = _update_ri_problem(prob.model, pnames, th_f,
                                            prob.ri_estimate_param, prob.ri_param_builder)
                    sol = solve_ri_kalman(rp)
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                end
                shk_names_override = _riss_joint_matrices(sol).shock_names

            elseif prob.model isa _CompiledSpec
                ss_key = Float64[th_f[i] for i in part.ss_idx]
                dyn_key = Float64[th_f[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
                if c.last_sol !== nothing && c.last_dyn_key == dyn_key
                    sol = c.last_sol
                else
                    if _spec_has_household(prob.model)
                        ns = _update_ha_params(prob.model, pnames, th_f)
                        Th = prob.solver isa SSJ ? prob.solver.T_horizon : _HA_DEFAULT_T_HORIZON
                        nred = prob.solver isa SSJ ? prob.solver.n_reduced : 15
                        if c.last_ss !== nothing && c.last_ss_key == ss_key
                            sol = solve(ns; method=:ssj, ss=c.last_ss,
                                        cached_block_jacs=c.last_block_jacs,
                                        T_horizon=Th, n_reduced=nred)
                            c.last_dyn_key = copy(dyn_key)
                            c.last_sol = sol
                        else
                            ss_obj = compute_steady_state(ns)
                            jac_cache = Dict{Symbol,Any}()
                            sol = solve(ns; method=:ssj, ss=ss_obj,
                                        cached_block_jacs=jac_cache,
                                        T_horizon=Th, n_reduced=nred)
                            c.last_ss_key = copy(ss_key)
                            c.last_ss = ss_obj
                            c.last_block_jacs = jac_cache
                            c.last_dyn_key = copy(dyn_key)
                            c.last_sol = sol
                        end
                    else
                        npv = copy(prob.model.param_values)
                        for (i, pn) in enumerate(pnames)
                            haskey(npv, pn) && (npv[pn] = th_f[i])
                        end
                        ns_raw = _respec(prob.model, npv)
                        guess = (c.last_ss isa Vector{Float64} && length(c.last_ss) == ns_raw.n_endog) ?
                                c.last_ss : nothing
                        ns = if guess !== nothing
                            try
                                compute_steady_state(ns_raw; initial_guess=guess)
                            catch e_ss
                                (_benign_solve_error(e_ss) || e_ss isa DomainError || e_ss isa SpecificationError) || rethrow(e_ss)
                                compute_steady_state(ns_raw)
                            end
                        else
                            compute_steady_state(ns_raw)
                        end
                        sol = _solve_compiled_spec_with_solver(ns, prob.solver; threaded=false)
                        if !isempty(ns.steady_state) && all(isfinite, ns.steady_state)
                            c.last_ss = copy(ns.steady_state)
                        end
                        c.last_dyn_key = copy(dyn_key)
                        c.last_sol = sol
                    end
                end
                shk_names_override = string.(prob.model.exog)
            else
                return nothing
            end

            if (sol isa DSGESolution || sol isa HADSGESolution || sol isa SSJEconomySolution ||
                sol isa StickyInfoSolution || sol isa GERISolution || sol isa DispersedInfoSolution) &&
               !is_determined(sol)
                return nothing
            end
            pdict_obs = prob.model isa _CompiledSpec ?
                merge(Dict{Symbol,Float64}(prob.model.param_values), pdict) : pdict
            comp = compile_observation(prob.observation, _obs_sol_arg(sol), pdict_obs;
                                       T_obs=0, econ=(econ_eff isa Economy ? econ_eff : nothing))
            A = Matrix{Float64}(comp.G1)
            B = Matrix{Float64}(comp.impact)
            if !isempty(comp.Q) && size(comp.Q, 1) == size(B, 2) && comp.Q != I
                Lq_ab, ok_q = _generic_chol_factor(Matrix{Float64}(comp.Q))
                ok_q || return nothing
                B = B * Lq_ab
            end
            Z = Matrix{Float64}(comp.Z)
            n_st = size(A, 1)
            n_shk = size(B, 2)
            shk_names = (shk_names_override !== nothing && length(shk_names_override) == n_shk) ?
                        shk_names_override : ["e_$j" for j in 1:n_shk]
            return ABCDSystem{Float64}(A, B, Z * A, Z * B;
                                       state_names=["s_$i" for i in 1:n_st],
                                       obs_names=obs_names_str,
                                       shock_names=shk_names)
        catch e
            if _benign_solve_error(e) || e isa DomainError || e isa SpecificationError
                return nothing
            end
            rethrow(e)
        end
    end

    # Resolve lambda (:auto or finite positive / Inf)
    lam_w = if algo.lambda isa Symbol
        algo.lambda === :auto || throw(ArgumentError("lambda Symbol must be :auto; got :$(algo.lambda)"))
        abcd0 = _solve_abcd_econ(prob.theta0)
        abcd0 === nothing && throw(ArgumentError(
            "Cannot resolve lambda=:auto: baseline model failed to solve or is indeterminate"))
        Float64(select_dsge_var_lambda(abcd0, Y_Tn, p;
                                       include_intercept=algo.include_intercept,
                                       measurement_jitter=algo.measurement_jitter).lambda_hat)
    else
        lv = Float64(algo.lambda)
        isnan(lv) && throw(ArgumentError("lambda cannot be NaN"))
        (lv > 0 || isinf(lv)) || throw(ArgumentError("lambda must be positive (or Inf); got $lv"))
        if !isinf(lv) && lv < lmin * (1.0 - 2.0 * eps(Float64))
            throw(ArgumentError(
                "lambda=$lv is below the proper-prior minimum lambda_min = (n + k + 1) / T_obs = $lmin"))
        end
        lv
    end

    function eval_theta_econ(th::AbstractVector)
        abcd = _solve_abcd_econ(th)
        abcd === nothing && return nothing
        if nstates(abcd) > 0
            max_eig = maximum(abs, eigvals(abcd.A); init=0.0)
            max_eig > 1.0 + 1e-4 && return nothing
        end
        Gyy, Gxy, Gxx, Pstar, Sstar, Ostar, sn =
            _dsgevar_moments(abcd, p, algo.include_intercept, algo.measurement_jitter)
        lml = _dsgevar_logml_eval(Gyy, Gxy, Gxx, Pstar, Sstar, T_eff, lam_w,
                                  Y_eff, X, XtY, XtX, T_eff)
        isfinite(lml) || return nothing
        if has_joint
            lp_exact = logprior(ps, th)
            lp_base = _log_prior(Float64.(th), dp)
            (isfinite(lp_exact) && isfinite(lp_base)) || return nothing
            lml += lp_exact - lp_base
        end
        return (Gyy=Gyy, Gxy=Gxy, Gxx=Gxx, Phi_star=Pstar, Sigma_u_star=Sstar,
                Omega_star=Ostar, obs_names=abcd.obs_names, shock_names=sn, logml=lml)
    end

    use_thr_dv = !(prob.model isa Economy && _economy_is_multi_block_dag(prob.model)) &&
                 !(prob.model isa _CompiledSpec && _spec_has_household(prob.model))
    return _dsgevar_joint_from_evaluator(
        eval_theta_econ, copy(prob.theta0), dp, copy(pnames),
        Y_Tn, Y_eff, X, XtY, XtX, T_eff, p, n, k, lam_w, lmin, Float64;
        method=algo.method, include_intercept=algo.include_intercept,
        n_draws=algo.n_draws, burnin=algo.burnin, n_particles=algo.n_particles,
        step_scale=algo.step_scale, solver_name=string(typeof(prob.solver).name.name),
        rng=rng, seed=seed, threaded=use_thr_dv, dates=prob.dates)
end

function Distributions.estimate(prob::EstimationProblem, algo::DSGEVAR;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    Y_Tn = Matrix{Float64}(prob.data') # T × n_obs
    # Sample deep structural parameters θ ~ p(θ | Y, λ) across RA Economy, HA/multi-block
    # Economy, RationalInattentionProblem, and _CompiledSpec (A14)
    return _estimate_economy_dsgevar(prob, algo, Y_Tn, ps, rng_eff, seed)
end

function _extract_moments_at_theta(prob::EstimationProblem, theta::AbstractVector{S},
                                   n_lags::Int) where {S<:Real}
    pnames = prob.param_names
    pdict = Dict{Symbol,S}(pnames[i] => theta[i] for i in eachindex(pnames))
    if S <: ForwardDiff.Dual && prob.model isa Economy &&
       !_economy_is_multi_block_dag(prob.model) && !_has_ri_spec(prob.model) &&
       (prob.solver isa Perturbation && prob.solver.order == 1)
        base_d = _economy_ad_base_ss(prob.model, pnames, theta)
        base_d === nothing && return nothing
        comp = compile_observation(prob.observation, base_d, pdict;
                                   T_obs=0, econ=prob.model)
        G1, B, Z, H, Q = comp.G1, comp.impact, comp.Z, comp.H, comp.Q
        RQR = B * Q * B'
        P = _dlyap_generic(G1, RQR)
        n_obs = size(Z, 1)
        moms = S[]
        # Lag-0 symmetric covariance entries
        G0 = Z * P * Z' + H
        for j in 1:n_obs, i in j:n_obs
            push!(moms, G0[i, j])
        end
        # Autocovariances at lags 1..n_lags
        Gk = Matrix{S}(I, size(G1, 1), size(G1, 1))
        for _ in 1:n_lags
            Gk = Gk * G1
            Glag = Z * Gk * P * Z'
            for j in 1:n_obs, i in 1:n_obs
                push!(moms, Glag[i, j])
            end
        end
        return moms
    end

    theta_f = Float64[Float64(ForwardDiff.value(x)) for x in theta]
    _, sol, comp = _solve_problem_at_theta(prob, theta_f)
    if (sol isa DSGESolution || sol isa HADSGESolution) && !is_determined(sol)
        return nothing
    end
    G1, B, Z, H, Q = comp.G1, comp.impact, comp.Z, comp.H, comp.Q
    RQR = B * Q * B'
    P = _dlyap(Matrix{Float64}(G1), Matrix{Float64}(RQR))
    n_obs = size(Z, 1)
    moms = Float64[]
    G0 = Z * P * Z' + H
    for j in 1:n_obs, i in j:n_obs
        push!(moms, G0[i, j])
    end
    Gk = Matrix{Float64}(I, size(G1, 1), size(G1, 1))
    for _ in 1:n_lags
        Gk = Gk * G1
        Glag = Z * Gk * P * Z'
        for j in 1:n_obs, i in 1:n_obs
            push!(moms, Glag[i, j])
        end
    end
    return moms
end

function _sample_autocov_moments(data::AbstractMatrix{S}, n_lags::Int) where {S<:Real}
    n_obs, T_obs = size(data)
    inv_T = one(S) / S(T_obs)
    mu = vec(sum(data; dims=2)) .* inv_T
    Xc = data .- mu
    moms = S[]
    sizehint!(moms, div(n_obs * (n_obs + 1), 2) + n_lags * n_obs * n_obs)
    G0 = (Xc * Xc') .* inv_T
    @inbounds for j in 1:n_obs, i in j:n_obs
        push!(moms, G0[i, j])
    end
    @inbounds for k in 1:n_lags
        Gk = (Xc[:, (k + 1):end] * Xc[:, 1:(end - k)]') .* inv_T
        for j in 1:n_obs, i in 1:n_obs
            push!(moms, Gk[i, j])
        end
    end
    return moms
end

"""
    _sample_autocov_contributions(data::AbstractMatrix{Float64}, n_lags::Int) -> Matrix{Float64}

Compute per-observation moment contributions `H` (`T_obs × m_dim`) whose column
means match [`_sample_autocov_moments`](@ref) identically, enabling valid
Newey-West HAC long-run covariance estimation `Ω_hat` for GMM/SMM (`#1063`, `#1065`).
"""
function _sample_autocov_contributions(data::AbstractMatrix{Float64}, n_lags::Int)
    n_obs, T_obs = size(data)
    mu = vec(mean(data; dims=2))
    Xc = data .- mu
    m_dim = div(n_obs * (n_obs + 1), 2) + n_lags * n_obs * n_obs
    H = zeros(Float64, T_obs, m_dim)
    @inbounds for t in 1:T_obs
        col = 1
        for j in 1:n_obs, i in j:n_obs
            H[t, col] = Xc[i, t] * Xc[j, t]
            col += 1
        end
        for k in 1:n_lags
            if t > k
                for j in 1:n_obs, i in 1:n_obs
                    H[t, col] = Xc[i, t] * Xc[j, t - k]
                    col += 1
                end
            else
                col += n_obs * n_obs
            end
        end
    end
    return H
end

function _hac_moment_covariance(data::AbstractMatrix{Float64}, n_lags::Int)
    H = _sample_autocov_contributions(data, n_lags)
    H_c = H .- mean(H; dims=1)
    Om = Matrix{Float64}(lrcov(H_c; kernel=:bartlett, bandwidth=:andrews))
    return 0.5 * (Om + Om')
end

function _estimate_frequentist_gmm(prob::EstimationProblem,
                                   target_m::Vector{Float64},
                                   model_moment_fn::Function,
                                   method_sym::Symbol,
                                   optimizer::Symbol,
                                   max_iter::Int;
                                   weighting::Symbol=:identity,
                                   Omega_hat::Union{Nothing,Matrix{Float64}}=nothing,
                                   T_scale::Float64=Float64(size(prob.data, 2)),
                                   sim_infl::Float64=1.0,
                                   ad_capable::Bool=_pl_supports_ad(prob))
    d = length(prob.param_names)
    m_dim = length(target_m)
    lb, ub = _problem_bounds(prob)
    has_b = any(i -> isfinite(lb[i]) || isfinite(ub[i]), 1:d)
    pt = has_b ? ParameterTransform(lb, ub) : nothing
    ad_mode = ad_capable ? :auto : :fd

    function _make_obj(W_mat::Matrix{Float64})
        return function obj_theta(th::AbstractVector{S}) where {S<:Real}
            mt = try
                model_moment_fn(th)
            catch e
                (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
                nothing
            end
            mt === nothing && return S(1e12)
            diff = mt .- target_m
            Wdiff = W_mat * diff
            val = zero(promote_type(eltype(diff), Float64))
            @inbounds for i in eachindex(diff)
                val += diff[i] * Wdiff[i]
            end
            return isfinite(ForwardDiff.value(val)) ? val : S(1e12)
        end
    end

    th0 = copy(prob.theta0)
    for i in 1:d
        span = isfinite(lb[i]) && isfinite(ub[i]) ? ub[i] - lb[i] : 1.0
        isfinite(lb[i]) && th0[i] <= lb[i] && (th0[i] = lb[i] + 1e-6 * span)
        isfinite(ub[i]) && th0[i] >= ub[i] && (th0[i] = ub[i] - 1e-6 * span)
    end

    function _run_opt(W_mat::Matrix{Float64}, th_start::Vector{Float64})
        obj_fn = _make_obj(W_mat)
        if has_b
            phi0 = to_unconstrained(pt, th_start)
            r = _minimize_unconstrained(phi -> obj_fn(to_constrained(pt, phi)), phi0;
                                        method=optimizer, ad=ad_mode, iterations=max_iter)
            return r, Vector{Float64}(to_constrained(pt, r.minimizer))
        else
            r = _minimize_unconstrained(obj_fn, th_start; method=optimizer, ad=ad_mode,
                                        iterations=max_iter)
            return r, Float64.(r.minimizer)
        end
    end

    # Identify active (non-degenerate stochastic) moment rows so zero-variance
    # normalization entries (e.g. h=0 unit shock impact in LP-IV) neither blow up
    # diagonal weights nor degrade efficient two-step weighting (A15)
    act_idx = Int[]
    if Omega_hat !== nothing
        d_om_all = diag(Omega_hat)
        d_max_all = maximum(abs, d_om_all; init=0.0)
        tol_act = max(1e-14 * d_max_all, eps(Float64))
        act_idx = findall(i -> isfinite(d_om_all[i]) && d_om_all[i] > tol_act, 1:m_dim)
    end

    # Step 1 weighting matrix
    W = Matrix{Float64}(I, m_dim, m_dim)
    is_efficient = false
    W_act_eff = nothing
    if weighting === :diagonal && Omega_hat !== nothing && !isempty(act_idx)
        d_om = diag(Omega_hat)
        w_inact = 1.0 / max(median(d_om[act_idx]), eps(Float64))
        w_diag = Float64[i in act_idx ? 1.0 / d_om[i] : w_inact for i in 1:m_dim]
        W = Matrix{Float64}(Diagonal(w_diag))
    end

    res, th_hat = _run_opt(W, th0)

    # Step 2 efficient weighting under :two_step / :optimal / :efficient (#1063, #1065, A15)
    if weighting in (:two_step, :optimal, :efficient) && Omega_hat !== nothing && !isempty(act_idx)
        Om_act = Matrix{Float64}(0.5 .* (Omega_hat[act_idx, act_idx] .+ Omega_hat[act_idx, act_idx]'))
        sv = svdvals(Om_act)
        well_cond = !isempty(sv) && sv[1] > 0.0 && sv[end] >= sqrt(eps(Float64)) * sv[1]
        if well_cond
            W_act = Matrix{Float64}(robust_inv(Hermitian(Om_act)))
            W_act = 0.5 .* (W_act .+ W_act')
            W2 = zeros(Float64, m_dim, m_dim)
            W2[act_idx, act_idx] .= W_act
            if length(act_idx) < m_dim
                w_norm = max(median(abs.(diag(W_act))), 1.0)
                for i in 1:m_dim
                    i in act_idx || (W2[i, i] = w_norm)
                end
            end
            W_act_eff = W_act
            is_efficient = true
        else
            d_om = diag(Omega_hat)
            w_inact = 1.0 / max(median(d_om[act_idx]), eps(Float64))
            W2 = Matrix{Float64}(Diagonal([i in act_idx ? 1.0 / d_om[i] : w_inact for i in 1:m_dim]))
            is_efficient = false
        end
        W = W2
        res, th_hat = _run_opt(W, th_hat)
    end

    # Compute numerical/AD Jacobian of moments for valid sandwich asymptotic VCV (#1065)
    J = nothing
    if ad_capable
        J_ad = try
            ForwardDiff.jacobian(model_moment_fn, th_hat)
        catch e
            (e isa MethodError || e isa DomainError || _benign_solve_error(e)) || rethrow(e)
            nothing
        end
        if J_ad !== nothing && all(isfinite, J_ad)
            J = Matrix{Float64}(J_ad)
        end
    end
    if J === nothing
        step = 1e-5 * max(1.0, maximum(abs, th_hat))
        J = numerical_gradient(th -> Float64.(model_moment_fn(th)), th_hat; step=step)
    end
    m_hat = Float64.(model_moment_fn(th_hat))
    g_hat = m_hat .- target_m

    # Full sandwich covariance: sim_infl * (J'WJ)^{-1} (J' W Ω_hat W J) (J'WJ)^{-1} / T_scale
    vcov_mat = if Omega_hat !== nothing
        try
            JtWJ = J' * W * J
            bread = Matrix{Float64}(robust_inv(Hermitian(0.5 * (JtWJ + JtWJ'))))
            meat = J' * W * Omega_hat * W * J
            V = (sim_infl / T_scale) .* (bread * meat * bread)
            0.5 * (V + V')
        catch e
            (e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException ||
             e isa LinearAlgebra.PosDefException || e isa DomainError) || rethrow(e)
            fill(NaN, d, d)
        end
    else
        fill(NaN, d, d)
    end

    # χ² J-statistic is statistically valid ONLY under efficient weighting W = Ω_hat^{-1} (#1065, A15)
    n_act = isempty(act_idx) ? m_dim : length(act_idx)
    df = n_act - d
    J_stat, J_pval = if is_efficient && W_act_eff !== nothing && df > 0
        g_act = g_hat[act_idx]
        js = (T_scale / sim_infl) * dot(g_act, W_act_eff * g_act)
        (Float64(js), Float64(ccdf(Chisq(df), max(js, 0.0))))
    else
        (NaN, NaN)
    end

    _, sol_hat, _ = _solve_problem_at_theta(prob, th_hat)
    sol_dsge = sol_hat isa DSGESolution ? sol_hat :
               (sol_hat isa HADSGESolution ? sol_hat.linear_solution : nothing)
    if sol_dsge === nothing
        _, _, comp_hat = _solve_problem_at_theta(prob, th_hat)
        ny = size(comp_hat.G1, 1)
        ne = size(comp_hat.impact, 2)
        _zfn = (yt, yl, yle, e, p) -> 0.0
        u_syms = Symbol[Symbol("s_", i) for i in 1:ny]
        e_syms = Symbol[Symbol("e_", i) for i in 1:ne]
        dummy_sp = _CompiledSpec{Float64}(
            u_syms, e_syms, copy(prob.param_names),
            Dict{Symbol,Float64}(prob.param_names[i] => th_hat[i] for i in 1:d),
            _NamedEquation[_NamedEquation(u, u, :($u[t]), _zfn) for u in u_syms],
            0, Int[], zeros(Float64, ny))
        lin_dummy = LinearDSGE{Float64}(
            Matrix{Float64}(I, ny, ny), Matrix{Float64}(comp_hat.G1),
            zeros(Float64, ny), Matrix{Float64}(comp_hat.impact),
            zeros(Float64, ny, 0), dummy_sp)
        sol_dsge = DSGESolution{Float64}(
            comp_hat.G1, comp_hat.impact, zeros(Float64, ny),
            [1, 1], :ssj, ComplexF64.(eigvals(comp_hat.G1)), dummy_sp, lin_dummy)
    end
    return DSGEEstimation{Float64}(
        th_hat, vcov_mat, copy(prob.param_names), method_sym,
        J_stat, J_pval, sol_dsge, res.converged, sol_dsge.spec,
        size(prob.data, 2))
end

function _validate_moments_vcov(mvcov::Union{Nothing,Matrix{Float64}}, n_mom::Int, caller::String)
    mvcov === nothing && return nothing
    size(mvcov) == (n_mom, n_mom) || throw(DimensionMismatch(
        "$caller: moments_vcov size $(size(mvcov)) must match target moment dimension ($n_mom, $n_mom)."))
    return mvcov
end

function _resolve_irf_shock_cols(prob::EstimationProblem, shock_var::String, n_shk::Int)
    n_shk == 1 && return Int[1]
    shk_names = if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
        string.(_ensure_compiled(prob.model).exog)
    elseif prob.model isa _CompiledSpec
        string.(prob.model.exog)
    else
        String[]
    end
    idx = findfirst(==(shock_var), shk_names)
    if idx === nothing
        clean = replace(shock_var, r"^(?:ε_|eps_|e_)" => "")
        idx = findfirst(s -> replace(s, r"^(?:ε_|eps_|e_)" => "") == clean, shk_names)
    end
    idx !== nothing && return Int[idx]
    throw(ArgumentError(
        "estimate(prob, IRFMatching()): LPImpulseResponse targets single shock \"$shock_var\", " *
        "but model has $n_shk shocks ($shk_names) and no shock name matches — specify a 1-shock model " *
        "or pass a full multi-shock ImpulseResponse / target Array."))
end

function Distributions.estimate(prob::EstimationProblem, algo::AnalyticalGMM;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    if prob.moments isa Function
        fn = prob.moments
        _, sol0, comp0 = _solve_problem_at_theta(prob, prob.theta0)
        local mfn, m0, ad_ok_fn, per_obs_mat
        per_obs_mat = false
        # Detect custom analytical moment condition arity cleanly without swallowing user BoundsError/DimensionMismatch
        has3 = applicable(fn, sol0, comp0, prob.data) && !applicable(fn, prob.theta0) &&
               !applicable(fn, prob.theta0, prob.data)
        has2_sc = hasmethod(fn, Tuple{typeof(sol0), typeof(comp0)}) &&
                  !hasmethod(fn, Tuple{Vector{Float64}, Matrix{Float64}})
        has2_td = hasmethod(fn, Tuple{Vector{Float64}, Matrix{Float64}}) &&
                  !hasmethod(fn, Tuple{typeof(sol0), typeof(comp0)})
        has2_any = applicable(fn, prob.theta0, prob.data)
        has1_mat_only = hasmethod(fn, Tuple{Matrix{Float64}}) && !hasmethod(fn, Tuple{Vector{Float64}})
        if has1_mat_only
            throw(ArgumentError(
                "estimate(prob, AnalyticalGMM()): moments function accepts only a data matrix; " *
                "AnalyticalGMM expects analytical moment conditions g(θ, data), g(θ), or g(sol, comp) — " *
                "use SMM() for simulated data-moment functions."))
        end
        if has3
            mfn = th -> begin
                _, sol, comp = _solve_problem_at_theta(prob, Float64.(ForwardDiff.value.(th)))
                if (sol isa DSGESolution || sol isa HADSGESolution || sol isa SSJEconomySolution) && !is_determined(sol)
                    return nothing
                end
                fn(sol, comp, prob.data)
            end
            m0 = mfn(prob.theta0)
            ad_ok_fn = false
        elseif has2_sc
            mfn = th -> begin
                _, sol, comp = _solve_problem_at_theta(prob, Float64.(ForwardDiff.value.(th)))
                if (sol isa DSGESolution || sol isa HADSGESolution || sol isa SSJEconomySolution) && !is_determined(sol)
                    return nothing
                end
                fn(sol, comp)
            end
            m0 = mfn(prob.theta0)
            ad_ok_fn = false
        elseif has2_td
            mfn = th -> fn(th, prob.data)
            m0 = mfn(prob.theta0)
            ad_ok_fn = true
        elseif has2_any
            mode_2 = :td
            m0_try = try
                fn(prob.theta0, prob.data)
            catch e
                if e isa MethodError || (e isa ErrorException && occursin("has no field", e.msg))
                    mode_2 = :sc
                    fn(sol0, comp0)
                else
                    rethrow(e)
                end
            end
            if mode_2 === :td
                mfn = th -> fn(th, prob.data)
                m0 = m0_try
                ad_ok_fn = true
            else
                mfn = th -> begin
                    _, sol, comp = _solve_problem_at_theta(prob, Float64.(ForwardDiff.value.(th)))
                    if (sol isa DSGESolution || sol isa HADSGESolution || sol isa SSJEconomySolution) && !is_determined(sol)
                        return nothing
                    end
                    fn(sol, comp)
                end
                m0 = m0_try
                ad_ok_fn = false
            end
        elseif applicable(fn, prob.theta0)
            m0 = try
                fn(prob.theta0)
            catch e
                if (e isa MethodError || e isa DimensionMismatch) && applicable(fn, prob.data)
                    try
                        dm_test = fn(prob.data)
                        if dm_test isa AbstractVector
                            throw(ArgumentError(
                                "estimate(prob, AnalyticalGMM()): moments function expects an (n_obs × T) data matrix — " *
                                "use SMM() for simulated data-moment functions, or pass analytical moment conditions g(θ, data) / g(θ) / g(sol, comp)."))
                        end
                    catch e2
                        e2 isa ArgumentError && rethrow(e2)
                    end
                end
                rethrow(e)
            end
            mfn = th -> fn(th)
            ad_ok_fn = true
        else
            throw(ArgumentError(
                "estimate(prob, AnalyticalGMM()): unsupported moments function signature — " *
                "expected g(θ, data), g(θ), g(sol, comp), or g(sol, comp, data)."))
        end
        m0 === nothing && throw(ArgumentError(
            "estimate(prob, AnalyticalGMM()): custom moments function returned nothing at theta0."))
        if m0 isa AbstractMatrix
            per_obs_mat = true
            m_dim = size(m0, 2)
            base_mfn = mfn
            mfn = th -> begin
                G = base_mfn(th)
                G === nothing ? nothing : vec(mean(G; dims=1))
            end
            target_m = zeros(Float64, m_dim)
            Omega_hat = if prob.moments_vcov !== nothing
                _validate_moments_vcov(prob.moments_vcov, m_dim, "estimate(prob, AnalyticalGMM())")
            else
                Gc = Matrix{Float64}(m0) .- mean(Matrix{Float64}(m0); dims=1)
                Om = Matrix{Float64}(lrcov(Gc; kernel=:bartlett, bandwidth=:andrews))
                0.5 .* (Om .+ Om')
            end
            T_scale = prob.moments_vcov !== nothing ? 1.0 : Float64(size(m0, 1))
        elseif m0 isa AbstractVector
            m_dim = length(m0)
            m_dim >= 1 || throw(ArgumentError(
                "estimate(prob, AnalyticalGMM()): custom moments function returned an empty vector."))
            target_m = zeros(Float64, m_dim)
            Omega_hat = _validate_moments_vcov(prob.moments_vcov, m_dim, "estimate(prob, AnalyticalGMM())")
            T_scale = prob.moments_vcov !== nothing ? 1.0 : Float64(size(prob.data, 2))
        else
            throw(ArgumentError(
                "estimate(prob, AnalyticalGMM()): custom moments function must return an AbstractVector (or T × m Matrix), got $(typeof(m0))."))
        end
        return _estimate_frequentist_gmm(prob, target_m, mfn, :analytical_gmm,
                                         algo.optimizer, algo.max_iter;
                                         weighting=algo.weighting, Omega_hat=Omega_hat,
                                         T_scale=T_scale, ad_capable=ad_ok_fn)
    end

    custom_m = prob.moments isa AbstractVector
    if prob.moments !== nothing && !custom_m
        throw(ArgumentError(
            "estimate(prob, AnalyticalGMM()): moments must be nothing, an AbstractVector, or a Function, got $(typeof(prob.moments))."))
    end
    target_m = custom_m ? Float64.(prob.moments) :
               _sample_autocov_moments(prob.data, algo.n_lags)
    Omega_hat = if prob.moments_vcov !== nothing
        _validate_moments_vcov(prob.moments_vcov, length(target_m), "estimate(prob, AnalyticalGMM())")
    elseif custom_m
        nothing
    else
        _hac_moment_covariance(prob.data, algo.n_lags)
    end
    T_scale = prob.moments_vcov !== nothing ? 1.0 : Float64(size(prob.data, 2))
    mfn = th -> _extract_moments_at_theta(prob, th, algo.n_lags)
    return _estimate_frequentist_gmm(prob, target_m, mfn, :analytical_gmm,
                                     algo.optimizer, algo.max_iter;
                                     weighting=algo.weighting, Omega_hat=Omega_hat,
                                     T_scale=T_scale)
end

function Distributions.estimate(prob::EstimationProblem, algo::IRFMatching;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    if prob.moments === nothing
        throw(ArgumentError(
            "estimate(prob, IRFMatching()): explicit empirical IRF targets must be supplied via " *
            "EstimationProblem(...; moments=...) — pass an ImpulseResponse, LPImpulseResponse, " *
            "BayesianImpulseResponse, or target Array (use AnalyticalGMM() for autocovariance matching)."))
    end

    _, _, comp0 = _solve_problem_at_theta(prob, prob.theta0)
    n_obs0 = size(comp0.Z, 1)
    n_shk0 = size(comp0.impact, 2)
    shock_cols = collect(1:n_shk0)

    local H_use::Int, target_irf::Vector{Float64}, Omega_hat::Union{Nothing,Matrix{Float64}}
    if prob.moments isa LPImpulseResponse
        H_use = min(algo.horizon, size(prob.moments.values, 1))
        shock_cols = _resolve_irf_shock_cols(prob, prob.moments.shock_var, n_shk0)
        target_irf = vec(Float64.(prob.moments.values[1:H_use, :]))
        n_mom = length(target_irf)
        Omega_hat = if prob.moments_vcov !== nothing
            _validate_moments_vcov(prob.moments_vcov, n_mom, "estimate(prob, IRFMatching())")
        elseif prob.moments._cross_cov !== nothing
            n_resp = size(prob.moments.values, 2)
            Om = zeros(Float64, n_mom, n_mom)
            for j in 1:n_resp
                rng_j = ((j - 1) * H_use + 1):(j * H_use)
                blk = Matrix{Float64}(prob.moments._cross_cov[j][1:H_use, 1:H_use])
                Om[rng_j, rng_j] .= 0.5 .* (blk .+ blk')
            end
            all(isfinite, Om) ? Om : nothing
        else
            ses = vec(Float64.(prob.moments.se[1:H_use, :]))
            all(isfinite, ses) ? Matrix{Float64}(Diagonal(ses .^ 2)) : nothing
        end
    elseif prob.moments isa BayesianImpulseResponse
        H_use = min(algo.horizon, size(prob.moments.point_estimate, 1))
        target_irf = vec(Float64.(prob.moments.point_estimate[1:H_use, :, :]))
        n_mom = length(target_irf)
        Omega_hat = if prob.moments_vcov !== nothing
            _validate_moments_vcov(prob.moments_vcov, n_mom, "estimate(prob, IRFMatching())")
        elseif prob.moments._draws !== nothing && size(prob.moments._draws, 1) >= 2
            R_b = size(prob.moments._draws, 1)
            D_b = Matrix{Float64}(undef, n_mom, R_b)
            for r in 1:R_b
                D_b[:, r] = vec(@view prob.moments._draws[r, 1:H_use, :, :])
            end
            Om = cov(D_b; dims=2)
            0.5 .* (Om .+ Om')
        else
            nothing
        end
    elseif prob.moments isa ImpulseResponse
        H_use = min(algo.horizon, size(prob.moments.values, 1))
        target_irf = vec(Float64.(prob.moments.values[1:H_use, :, :]))
        n_mom = length(target_irf)
        Omega_hat = if prob.moments_vcov !== nothing
            _validate_moments_vcov(prob.moments_vcov, n_mom, "estimate(prob, IRFMatching())")
        elseif prob.moments._draws !== nothing && size(prob.moments._draws, 1) >= 2
            R_b = size(prob.moments._draws, 1)
            D_b = Matrix{Float64}(undef, n_mom, R_b)
            for r in 1:R_b
                D_b[:, r] = vec(@view prob.moments._draws[r, 1:H_use, :, :])
            end
            Om = cov(D_b; dims=2)
            0.5 .* (Om .+ Om')
        else
            nothing
        end
    elseif prob.moments isa AbstractArray
        if ndims(prob.moments) == 3
            H_use = min(algo.horizon, size(prob.moments, 1))
            target_irf = vec(Float64.(prob.moments[1:H_use, :, :]))
        elseif ndims(prob.moments) == 2
            H_use = min(algo.horizon, size(prob.moments, 1))
            target_irf = vec(Float64.(prob.moments[1:H_use, :]))
        elseif ndims(prob.moments) == 1
            H_use = algo.horizon
            target_irf = Float64.(prob.moments)
        else
            throw(ArgumentError(
                "estimate(prob, IRFMatching()): target IRF array must be 1D, 2D, or 3D, got $(ndims(prob.moments))D."))
        end
        Omega_hat = _validate_moments_vcov(prob.moments_vcov, length(target_irf), "estimate(prob, IRFMatching())")
    else
        throw(ArgumentError(
            "estimate(prob, IRFMatching()): unsupported moments type $(typeof(prob.moments)) — " *
            "expected ImpulseResponse, LPImpulseResponse, BayesianImpulseResponse, or AbstractArray."))
    end

    mfn = th -> begin
        _, sol, comp = _solve_problem_at_theta(prob, Float64.(th))
        if (sol isa DSGESolution || sol isa HADSGESolution || sol isa SSJEconomySolution ||
            sol isa StickyInfoSolution || sol isa GERISolution || sol isa DispersedInfoSolution) &&
           !is_determined(sol)
            return nothing
        end
        n_obs = size(comp.Z, 1)
        B_irf = Matrix{Float64}(comp.impact)
        if !isempty(comp.Q) && size(comp.Q, 1) == size(B_irf, 2) && comp.Q != I
            Lq_i, ok_q = _generic_chol_factor(Matrix{Float64}(comp.Q))
            ok_q || return nothing
            B_irf = B_irf * Lq_i
        end
        X = B_irf[:, shock_cols]
        n_shk_use = length(shock_cols)
        vals = zeros(Float64, H_use, n_obs, n_shk_use)
        for h in 1:H_use
            vals[h, :, :] = comp.Z * X
            X = comp.G1 * X
        end
        vec(vals)
    end
    m0 = mfn(prob.theta0)
    m0 === nothing && throw(ArgumentError(
        "estimate(prob, IRFMatching()): baseline model failed to solve or is indeterminate at theta0."))
    length(m0) == length(target_irf) || throw(DimensionMismatch(
        "estimate(prob, IRFMatching()): target IRF length ($(length(target_irf))) does not match " *
        "model IRF length ($(length(m0)) = H_use=$H_use × n_obs=$n_obs0 × n_shocks=$(length(shock_cols)))."))
    return _estimate_frequentist_gmm(prob, target_irf, mfn, :irf_matching,
                                     algo.optimizer, algo.max_iter;
                                     weighting=algo.weighting, Omega_hat=Omega_hat,
                                     T_scale=(Omega_hat !== nothing ? 1.0 : Float64(size(prob.data, 2))),
                                     ad_capable=false)
end

function _generic_chol_factor(M::AbstractMatrix{S}) where {S<:Real}
    n = size(M, 1)
    n == 0 && return zeros(S, 0, 0), true
    all(iszero, M) && return zeros(S, n, n), true
    # Diagonal fast path (Dual-safe even with zero diagonal entries)
    if isdiag(M)
        L = zeros(S, n, n)
        @inbounds for i in 1:n
            dii = M[i, i]
            v = ForwardDiff.value(dii)
            if v > zero(v)
                L[i, i] = sqrt(dii)
            elseif v < -1e-12
                return L, false
            end
        end
        return L, true
    end
    if S <: AbstractFloat
        C = cholesky(Hermitian(S(0.5) .* (Matrix{S}(M) .+ Matrix{S}(M)')); check=false)
        issuccess(C) && return Matrix{S}(C.L), true
        return zeros(S, n, n), false
    end
    Ms = Matrix{S}(S(0.5) .* (M .+ M'))
    L = zeros(S, n, n)
    ok, _ = _small_cholesky!(L, Ms)
    return L, ok
end

function Distributions.estimate(prob::EstimationProblem, algo::SMM;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    custom_fn = prob.moments isa Function
    custom_vec = prob.moments isa AbstractVector
    if prob.moments !== nothing && !custom_fn && !custom_vec
        throw(ArgumentError(
            "estimate(prob, SMM()): moments must be nothing, an AbstractVector, or a Function (Y::AbstractMatrix -> AbstractVector), got $(typeof(prob.moments))."))
    end
    if custom_fn
        applicable(prob.moments, prob.data) || throw(ArgumentError(
            "estimate(prob, SMM()): custom moments function must accept an (n_obs × T) data matrix and return a vector of moments."))
        t_raw = prob.moments(prob.data)
        t_raw isa AbstractVector || throw(ArgumentError(
            "estimate(prob, SMM()): custom moments function must return an AbstractVector, got $(typeof(t_raw))."))
        target_m = Float64.(t_raw)
        !isempty(target_m) && all(isfinite, target_m) || throw(ArgumentError(
            "estimate(prob, SMM()): custom moments function returned empty or non-finite target moments."))
    elseif custom_vec
        target_m = Float64.(prob.moments)
    else
        target_m = _sample_autocov_moments(prob.data, algo.n_lags)
    end
    Omega_hat = if prob.moments_vcov !== nothing
        _validate_moments_vcov(prob.moments_vcov, length(target_m), "estimate(prob, SMM())")
    elseif custom_fn || custom_vec
        nothing
    else
        _hac_moment_covariance(prob.data, algo.n_lags)
    end
    T_obs = size(prob.data, 2)
    T_scale_smm = prob.moments_vcov !== nothing ? 1.0 : Float64(T_obs)
    sim_infl = 1.0 + Float64(T_obs) / Float64(algo.n_sim * algo.T_sim)

    # Common random numbers for smooth, AD-differentiable SMM objective (zero global RNG; #1063)
    _, _, comp0 = _solve_problem_at_theta(prob, prob.theta0)
    n_st0 = size(comp0.G1, 1)
    n_shk = size(comp0.impact, 2)
    n_obs = size(comp0.Z, 1)
    # Decide stationary Cholesky vs CRN burn-in ONCE at theta0 so rank-deficient models
    # (jump variables with zero P_∞ eigenvalues) never flip branches on ±1e-20 noise
    # mid-optimization and create jump discontinuities for Nelder-Mead/L-BFGS (#1063).
    use_stationary_init = false
    if n_st0 > 0 && maximum(abs, eigvals(Matrix{Float64}(comp0.G1))) < 1.0 - 1e-6
        RQR0 = Matrix{Float64}(comp0.impact) * Matrix{Float64}(comp0.Q) * Matrix{Float64}(comp0.impact)'
        P_inf0 = _dlyap(Matrix{Float64}(comp0.G1), RQR0)
        eigs0 = eigvals(Symmetric(0.5 .* (P_inf0 .+ P_inf0')))
        use_stationary_init = !isempty(eigs0) && eigs0[end] > 0.0 && eigs0[1] > 1e-8 * eigs0[end]
    end
    crn_x0 = [randn(rng_eff, n_st0) for _ in 1:algo.n_sim]
    crn_burn = [randn(rng_eff, n_shk, algo.burn) for _ in 1:algo.n_sim]
    crn_shocks = [randn(rng_eff, n_shk, algo.T_sim) for _ in 1:algo.n_sim]
    crn_me = [randn(rng_eff, n_obs, algo.T_sim) for _ in 1:algo.n_sim]
    pnames = prob.param_names
    ad_ok = !custom_fn && _pl_supports_ad(prob)

    function sim_mfn(th::AbstractVector{S}) where {S<:Real}
        local comp
        if S <: ForwardDiff.Dual && ad_ok
            pdict_d = Dict{Symbol,S}(pnames[i] => th[i] for i in eachindex(pnames))
            base_d = _economy_ad_base_ss(prob.model, pnames, th)
            base_d === nothing && return nothing
            comp = compile_observation(prob.observation, base_d, pdict_d;
                                       T_obs=0, econ=prob.model)
        else
            _, sol, comp_f = _solve_problem_at_theta(prob, Float64[Float64(ForwardDiff.value(x)) for x in th])
            if (sol isa DSGESolution || sol isa HADSGESolution) && !is_determined(sol)
                return nothing
            end
            comp = comp_f
        end

        G1, B, Z, d_v, H_m, Q_m = comp.G1, comp.impact, comp.Z, comp.d, comp.H, comp.Q
        ET = promote_type(eltype(G1), eltype(B), eltype(Z), eltype(d_v), eltype(H_m), eltype(Q_m))
        G1_e = Matrix{ET}(G1)
        B_e = Matrix{ET}(B)
        Z_e = Matrix{ET}(Z)
        d_e = Vector{ET}(d_v)
        H_e = Matrix{ET}(H_m)
        Q_e = Matrix{ET}(Q_m)

        Lq, ok_q = _generic_chol_factor(Q_e)
        ok_q || return nothing
        has_me = !all(iszero, H_e)
        Lh = zeros(ET, n_obs, n_obs)
        if has_me
            Lh, ok_h = _generic_chol_factor(H_e)
            ok_h || return nothing
        end

        n_st = size(G1_e, 1)
        # Use exact stationary initial state draw x_0 ~ N(0, P_∞) only when P_∞ is
        # strictly positive definite at theta0 (fixed branch across θ for smooth CRN; #1063).
        Lp_init = nothing
        if use_stationary_init && n_st == n_st0
            G1_val = Matrix{Float64}(ForwardDiff.value.(G1_e))
            if maximum(abs, eigvals(G1_val)) < 1.0 - 1e-6
                RQR = B_e * Q_e * B_e'
                P_inf = ET <: ForwardDiff.Dual ? _dlyap_generic(G1_e, RQR) :
                        _dlyap(Matrix{Float64}(G1_e), Matrix{Float64}(RQR))
                Lp_cand, ok_p = _generic_chol_factor(P_inf)
                ok_p && (Lp_init = Lp_cand)
            end
        end

        # Pre-allocate all simulation buffers outside the inner time loop (#1063)
        Y_sim = Matrix{ET}(undef, n_obs, algo.T_sim)
        x = Vector{ET}(undef, n_st)
        x_next = Vector{ET}(undef, n_st)
        x0_buf = Vector{ET}(undef, n_st)
        y_buf = Vector{ET}(undef, n_obs)
        BLq = B_e * Lq
        Bsh = Matrix{ET}(undef, n_st, algo.T_sim)
        me_mat = has_me ? Matrix{ET}(undef, n_obs, algo.T_sim) : Matrix{ET}(undef, 0, 0)
        Bburn = (Lp_init === nothing && algo.burn > 0) ? Matrix{ET}(undef, n_st, algo.burn) : Matrix{ET}(undef, 0, 0)
        use_small_sim = !(ET <: AbstractFloat) || n_st <= _KALMAN_SMALL_DIM

        acc = zeros(ET, length(target_m))
        for s in 1:algo.n_sim
            if Lp_init !== nothing
                @inbounds for i in 1:n_st
                    x0_buf[i] = ET(crn_x0[s][i])
                end
                _small_mul_vec!(x, Lp_init, x0_buf)
            else
                fill!(x, zero(ET))
                if algo.burn > 0
                    if ET <: AbstractFloat
                        mul!(Bburn, BLq, crn_burn[s])
                    else
                        Bburn .= BLq * crn_burn[s]
                    end
                    @inbounds for t in 1:algo.burn
                        if use_small_sim
                            _small_mul_vec!(x_next, G1_e, x)
                        else
                            mul!(x_next, G1_e, x)
                        end
                        for i in 1:n_st
                            x[i] = x_next[i] + Bburn[i, t]
                        end
                    end
                end
            end

            if ET <: AbstractFloat
                mul!(Bsh, BLq, crn_shocks[s])
                has_me && mul!(me_mat, Lh, crn_me[s])
            else
                Bsh .= BLq * crn_shocks[s]
                has_me && (me_mat .= Lh * crn_me[s])
            end

            @inbounds for t in 1:algo.T_sim
                if use_small_sim
                    _small_mul_vec!(x_next, G1_e, x)
                else
                    mul!(x_next, G1_e, x)
                end
                for i in 1:n_st
                    x[i] = x_next[i] + Bsh[i, t]
                end
                if use_small_sim
                    _small_mul_vec!(y_buf, Z_e, x)
                else
                    mul!(y_buf, Z_e, x)
                end
                if has_me
                    for i in 1:n_obs
                        Y_sim[i, t] = y_buf[i] + d_e[i] + me_mat[i, t]
                    end
                else
                    for i in 1:n_obs
                        Y_sim[i, t] = y_buf[i] + d_e[i]
                    end
                end
            end
            acc .+= custom_fn ? prob.moments(Y_sim) : _sample_autocov_moments(Y_sim, algo.n_lags)
        end
        return acc ./ ET(algo.n_sim)
    end
    return _estimate_frequentist_gmm(prob, target_m, sim_mfn, :smm,
                                     algo.optimizer, algo.max_iter;
                                     weighting=algo.weighting, Omega_hat=Omega_hat,
                                     T_scale=T_scale_smm, sim_infl=sim_infl,
                                     ad_capable=ad_ok)
end

# =============================================================================
# Diagnostics, Identification, ABCD, Smoother, HD, Forecast & CG Slope
# =============================================================================

"""
    identify(prob::EstimationProblem; theta=prob.theta0, n_lags=5, tol_rel=1e-6)
        -> IdentificationDiagnostics{Float64}
    identification_diagnostics(prob::EstimationProblem; kwargs...)

Iskrev (2010) local identification rank test on `prob`, differentiating
analytical autocovariance moments with **exact `ForwardDiff`** through the
compiled `TapeKernel` + implicit RE differentiation!
"""
function identification_diagnostics(prob::EstimationProblem;
                                    theta::AbstractVector{<:Real}=prob.theta0,
                                    n_lags::Int=5,
                                    tol_rel::Real=1e-6)
    th_v = Float64.(theta)
    d = length(prob.param_names)
    length(th_v) == d || throw(DimensionMismatch(
        "identify: theta length ($(length(th_v))) must match param_names ($d)."))
    m0 = _extract_moments_at_theta(prob, th_v, n_lags)
    m0 === nothing && throw(ArgumentError(
        "identify: model does not solve at θ = $th_v."))
    n_m = length(m0)

    moment_map = th -> begin
        m = _extract_moments_at_theta(prob, th, n_lags)
        m === nothing ? fill(NaN, n_m) : m
    end
    J = try
        ForwardDiff.jacobian(moment_map, th_v)
    catch e
        (e isa MethodError || e isa DomainError || _benign_solve_error(e)) || rethrow(e)
        step = 1e-6 * max(1.0, maximum(abs, th_v))
        numerical_gradient(moment_map, th_v; step=step)
    end
    all(isfinite, J) || throw(ArgumentError(
        "identify: moment Jacobian contains non-finite entries near θ = $th_v."))
    F = svd(Matrix{Float64}(J); full=true)
    sv = F.S
    tol = Float64(tol_rel) * (isempty(sv) ? 1.0 : maximum(sv))
    r = count(>(tol), sv)
    null_cols = [k for k in 1:d if k > length(sv) || sv[k] <= tol]
    Nsp = Matrix{Float64}(F.V[:, null_cols])
    return IdentificationDiagnostics{Float64}(
        copy(prob.param_names), th_v, r, d, n_m, n_lags, Vector{Float64}(sv), tol, Nsp, r == d)
end

"""
    identify(prob::EstimationProblem; theta=prob.theta0, n_lags=5, tol_rel=1e-6) -> IdentificationDiagnostics{Float64}

Compute Iskrev (2010) local identification rank diagnostics on `prob` using
exact `ForwardDiff` differentiation of analytical autocovariance moments through
the compiled `TapeKernel`. Alias for [`identification_diagnostics`](@ref).

# Arguments
- `prob::EstimationProblem`: Structural estimation problem combining an `Economy`, `ObservationModel`, and `PriorSpec`.

# Keyword Arguments
- `theta::AbstractVector{<:Real}=prob.theta0`: Parameter vector at which local identification is evaluated.
- `n_lags::Int=5`: Number of autocovariance lags included in the moment vector.
- `tol_rel::Real=1e-6`: Relative singular-value threshold for numerical rank determination.

# Returns
- `IdentificationDiagnostics{Float64}`: Rank test diagnostics, singular values, and nullspace basis.

# See Also
[`identification_diagnostics`](@ref), [`EstimationProblem`](@ref)
"""
const identify = identification_diagnostics

"""
    to_abcd(prob::EstimationProblem; theta=prob.theta0) -> ABCDSystem{Float64}

Extract the canonical Fernández-Villaverde et al. (2007) `ABCDSystem` for
`prob`'s model and `ObservationModel` at parameter vector `theta` (works for
RA, HA, and RI models).
"""
function to_abcd(prob::EstimationProblem; theta::AbstractVector{<:Real}=prob.theta0)
    _, _, comp = _solve_problem_at_theta(prob, theta)
    A = Matrix{Float64}(comp.G1)
    B = Matrix{Float64}(comp.impact)
    Z = Matrix{Float64}(comp.Z)
    # In ABCD timing: x_{t+1} = A x_t + B ε_{t+1}, y_t = C x_{t-1} + D ε_t => C = Z * A, D = Z * B
    C_abcd = Z * A
    D_abcd = Z * B
    n_st = size(A, 1)
    n_shk = size(B, 2)
    st_names = ["s_$i" for i in 1:n_st]
    obs_names = string.(prob.observation.obs_names)
    shk_names = ["e_$j" for j in 1:n_shk]
    return ABCDSystem{Float64}(A, B, C_abcd, D_abcd;
                               state_names=st_names, obs_names=obs_names,
                               shock_names=shk_names)
end

"""
    check_invertibility(prob::EstimationProblem; theta=prob.theta0, kwargs...)

Check fundamentalness / poor man's invertibility (Fernández-Villaverde et al.
2007) on `prob` at parameter vector `theta`.

# Keyword Arguments
- `theta::AbstractVector{<:Real}=prob.theta0`: parameter vector at which the model is solved and converted via [`to_abcd`](@ref).
- `kwargs...`: additional keywords forwarded to [`check_invertibility`](@ref) on [`ABCDSystem`](@ref).
"""
function check_invertibility(prob::EstimationProblem;
                             theta::AbstractVector{<:Real}=prob.theta0,
                             kwargs...)
    return check_invertibility(to_abcd(prob; theta=theta); kwargs...)
end

"""
    smoother(prob::EstimationProblem; theta=prob.theta0) -> NamedTuple / KalmanSmootherResult

Run the Rauch–Tung–Striebel Kalman smoother on `prob` at parameter vector
`theta`. For Rational Inattention models (`RationalInattentionProblem` or RI
`Economy`), returns a `NamedTuple` containing the `KalmanSmootherResult` plus
explicit `latent_states` (``x_{t|T}``), `beliefs` (``\\hat{x}_{t|t,T}``), and
`ri_noise` (``\\psi_{t|T}``).
"""
function smoother(prob::EstimationProblem; theta::AbstractVector{<:Real}=prob.theta0)
    _, sol, comp = _solve_problem_at_theta(prob, theta)
    data_eff = comp.trend_mat === nothing ? prob.data : (prob.data .- comp.trend_mat)
    sm = _dsge_smoother_core(comp.state_space, Matrix{Float64}(data_eff))
    sm_dts = (prob.dates === nothing || isempty(prob.dates)) ? nothing : prob.dates
    sm = _attach_dates(sm, _coerce_model_dates(sm_dts; len=size(data_eff, 2)))
    if sol isa SimsKalmanSolution
        n_x = size(sol.problem.A, 1)
        m_fund = size(sol.problem.B, 2)
        latent = sm.smoothed_states[1:n_x, :]
        beliefs = sm.smoothed_states[(n_x + 1):(2 * n_x), :]
        ri_noise = size(sm.smoothed_shocks, 1) > m_fund ?
                   sm.smoothed_shocks[(m_fund + 1):end, :] : zeros(Float64, 0, size(data_eff, 2))
        return (smoother=sm, latent_states=latent, beliefs=beliefs, ri_noise=ri_noise)
    end
    return sm
end

"""
    historical_decomposition(prob::EstimationProblem; theta=prob.theta0) -> HistoricalDecomposition{Float64}

Compute the structural shock historical decomposition of `prob.data` under
`prob.model` and `prob.observation` at `theta` (works for RA, HA, and RI).

# Keyword Arguments
- `theta::AbstractVector{<:Real}=prob.theta0`: parameter vector at which the state-space model is evaluated.
"""
function historical_decomposition(prob::EstimationProblem;
                                  theta::AbstractVector{<:Real}=prob.theta0)
    _, sol, comp = _solve_problem_at_theta(prob, theta)
    data_eff = comp.trend_mat === nothing ? prob.data : (prob.data .- comp.trend_mat)
    sm = _dsge_smoother_core(comp.state_space, Matrix{Float64}(data_eff))
    n_obs, T_obs = size(data_eff)
    n_shk = size(comp.impact, 2)
    n_st = size(comp.G1, 1)

    contribs = zeros(Float64, T_obs, n_obs, n_shk)
    for j in 1:n_shk
        x = zeros(Float64, n_st)
        b_j = @view comp.impact[:, j]
        for t in 1:T_obs
            x = comp.G1 * x .+ b_j .* sm.smoothed_shocks[j, t]
            contribs[t, :, j] = comp.Z * x
        end
    end
    init_cond = zeros(Float64, T_obs, n_obs)
    x0 = sm.smoothed_states[:, 1] .- comp.impact * sm.smoothed_shocks[:, 1]
    x = comp.G1 * x0
    for t in 1:T_obs
        init_cond[t, :] = comp.Z * x .+ comp.d
        x = comp.G1 * x
    end
    shk_names = if sol isa SimsKalmanSolution
        _riss_joint_matrices(sol).shock_names
    elseif prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
        string.(_ensure_compiled(prob.model).exog)
    else
        ["shock_$j" for j in 1:n_shk]
    end
    hd_dts = (prob.dates === nothing || isempty(prob.dates)) ? nothing :
             String[string(d) for d in prob.dates]
    return HistoricalDecomposition{Float64}(
        contribs, init_cond, Matrix{Float64}(data_eff'),
        Matrix{Float64}(sm.smoothed_shocks'), T_obs,
        string.(prob.observation.obs_names), shk_names, :kalman_smoother;
        dates=hd_dts)
end

"""
    posterior_predictive(result::BayesianDSGE{T}; n_draws=100, h=0,
                         quantiles=T.(DEFAULT_QUANTILES_MACRO),
                         rng=Random.default_rng(), seed=nothing) -> NamedTuple

Draw posterior predictive observable paths (in-sample when `h == 0`, or
`h`-step ahead), automatically restoring observation trends and inverting any
`result.prefilter` onto the raw observed scale.

# Keyword Arguments
- `n_draws::Int=100`: number of posterior parameter draws sampled to form predictive paths.
- `h::Int=0`: simulation horizon (`0` matches the stored sample length `size(result.data, 2)`).
- `quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO)`: predictive quantile levels reported across draws.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for draw and shock simulation.
- `seed::Union{Integer,Nothing}=nothing`: optional RNG seed for reproducible predictive simulation.
"""
function posterior_predictive(result::BayesianDSGE{T};
                              n_draws::Int=100,
                              h::Int=0,
                              quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO),
                              rng::AbstractRNG=Random.default_rng(),
                              seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    q_vec = T.(_validate_quantiles(quantiles))
    T_sim = h > 0 ? h : max(size(result.data, 2), 10)
    n_total = size(result.theta_draws, 1)
    n_use = min(n_draws, n_total)
    idx = randperm(rng, n_total)[1:n_use]

    ss_ref = result.state_space
    ss_ref isa DSGEStateSpace || throw(ArgumentError(
        "posterior_predictive: requires a linear DSGEStateSpace on BayesianDSGE."))
    n_obs = size(ss_ref.Z, 1)
    n_st = size(ss_ref.G1, 1)
    n_shk = size(ss_ref.impact, 2)

    paths = zeros(T, n_use, T_sim, n_obs)

    for (s, di) in enumerate(idx)
        ss_s = ss_ref
        th_di = Vector{T}(vec(result.theta_draws[di, :]))
        comp_s = nothing
        if haskey(result.solver_kwargs, :estimation_problem)
            try
                _, _, comp_s = _solve_problem_at_theta(result.solver_kwargs.estimation_problem, th_di)
                comp_s.state_space !== nothing && (ss_s = comp_s.state_space)
            catch e
                (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
            end
        elseif result.spec isa _CompiledSpec
            try
                _, ss_cand = _build_solution_at_theta(result.spec, result.param_names, th_di,
                                                      result.observables, result.measurement_error,
                                                      result.solver, result.solver_kwargs;
                                                      build_observation=true)
                ss_cand isa DSGEStateSpace && (ss_s = ss_cand)
            catch e
                (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
            end
        end
        n_st_s = size(ss_s.G1, 1)
        n_shk_s = size(ss_s.impact, 2)
        Lq_s = (n_shk_s == 0 || all(iszero, ss_s.Q)) ? zeros(T, n_shk_s, n_shk_s) :
               Matrix{T}(safe_cholesky(Hermitian(T(0.5) * (ss_s.Q + ss_s.Q')); silent=true))
        Lh_s = all(iszero, ss_s.H) ? zeros(T, n_obs, n_obs) :
               Matrix{T}(safe_cholesky(Hermitian(T(0.5) * (ss_s.H + ss_s.H')); silent=true))
        # Draw stationary initial state x_0 ~ N(0, P_∞) when G1 is stationary (A17)
        x = zeros(T, n_st_s)
        if n_st_s > 0 && n_shk_s > 0
            G1_f = Matrix{Float64}(ss_s.G1)
            if maximum(abs, eigvals(G1_f); init=0.0) < 1.0 - 1e-6
                RQR_f = Matrix{Float64}(ss_s.impact) * Matrix{Float64}(ss_s.Q) * Matrix{Float64}(ss_s.impact)'
                RQR_f = 0.5 .* (RQR_f .+ RQR_f')
                P0_f = _dlyap(G1_f, RQR_f)
                P0_f = 0.5 .* (P0_f .+ P0_f')
                ev_p = eigen(Symmetric(P0_f))
                sqrt_lam = sqrt.(max.(ev_p.values, 0.0))
                x = T.(ev_p.vectors * (sqrt_lam .* randn(rng, n_st_s)))
            end
        end
        for t in 1:T_sim
            eps_t = Lq_s * randn(rng, T, n_shk_s)
            me_t = Lh_s * randn(rng, T, n_obs)
            x = ss_s.G1 * x + ss_s.impact * eps_t
            y_t = ss_s.Z * x .+ ss_s.d .+ me_t
            paths[s, t, :] = y_t
        end
        if comp_s !== nothing && comp_s.trend_mat !== nothing && size(comp_s.trend_mat, 2) >= T_sim
            paths[s, :, :] .+= Matrix{T}((@view comp_s.trend_mat[:, 1:T_sim])')
        elseif result.trends !== nothing && result.spec isa _CompiledSpec
            p_draw = copy(result.spec.param_values)
            for (k, pn) in enumerate(result.param_names)
                p_draw[pn] = result.theta_draws[di, k]
            end
            tr_m = _trend_matrix(result.trends, p_draw, T_sim, T)
            paths[s, :, :] .+= Matrix{T}(tr_m')
        end
        if result.prefilter !== nothing
            inv_p = invert_prefilter(result.prefilter, Matrix{T}(paths[s, :, :]'))
            paths[s, :, :] .= Matrix{T}(inv_p')
        end
    end

    n_q = length(q_vec)
    q_arr = zeros(T, T_sim, n_obs, n_q)
    med = zeros(T, T_sim, n_obs)
    for j in 1:n_obs, t in 1:T_sim
        col = @view paths[:, t, j]
        med[t, j] = median(col)
        for (iq, q) in enumerate(q_vec)
            q_arr[t, j, iq] = quantile(col, q)
        end
    end
    return (point_estimate=med, quantiles=q_arr, quantile_levels=q_vec,
            all_paths=paths, variables=string.(result.observables))
end

"""
    forecast(result::BayesianDSGE{T}, h::Int;
             quantiles=T.(DEFAULT_QUANTILES_MACRO),
             n_draws=200, rng=Random.default_rng(), seed=nothing) -> NamedTuple

Compute `h`-step ahead forecasts from `result` starting at the Kalman-smoothed
terminal state, automatically adding back `result.trends` and inverting
`result.prefilter` onto the raw observed scale.

# Keyword Arguments
- `quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO)`: forecast fan quantile levels.
- `n_draws::Int=200`: number of Monte Carlo shock trajectories simulated for forecast quantiles.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for forecast simulation.
- `seed::Union{Integer,Nothing}=nothing`: optional RNG seed for reproducible forecast simulation.
"""
function forecast(result::BayesianDSGE{T}, h::Int;
                  quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO),
                  n_draws::Int=200,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    h >= 1 || throw(ArgumentError("forecast: horizon h must be >= 1, got $h."))
    ss_ref = result.state_space
    ss_ref isa DSGEStateSpace || throw(ArgumentError(
        "forecast(::BayesianDSGE): requires a linear DSGEStateSpace."))
    T_obs = size(result.data, 2)
    n_obs = size(ss_ref.Z, 1)
    n_st = size(ss_ref.G1, 1)
    n_shk = size(ss_ref.impact, 2)

    # Terminal state from RTS smoother on stored estimation data
    x_T = if T_obs >= 1
        data_sm = if result.trends !== nothing && result.spec isa _CompiledSpec
            result.data .- _trend_matrix(result.trends, result.spec.param_values, T_obs, T)
        else
            result.data
        end
        sm = _dsge_smoother_core(ss_ref, data_sm)
        copy(sm.smoothed_states[:, end])
    else
        zeros(T, n_st)
    end

    # Point forecast (conditional mean) + Monte Carlo predictive fan
    pt_filt = zeros(T, n_obs, h)
    x_c = copy(x_T)
    for k in 1:h
        x_c = ss_ref.G1 * x_c
        pt_filt[:, k] = ss_ref.Z * x_c .+ ss_ref.d
    end

    Lq = all(iszero, ss_ref.Q) ? zeros(T, n_shk, n_shk) :
         Matrix{T}(safe_cholesky(0.5 * (ss_ref.Q + ss_ref.Q'); silent=true))
    Lh = all(iszero, ss_ref.H) ? zeros(T, n_obs, n_obs) :
         Matrix{T}(safe_cholesky(0.5 * (ss_ref.H + ss_ref.H'); silent=true))
    sim_paths = zeros(T, n_draws, n_obs, h)
    for s in 1:n_draws
        xs = copy(x_T)
        for k in 1:h
            xs = ss_ref.G1 * xs + ss_ref.impact * (Lq * randn(rng, T, n_shk))
            sim_paths[s, :, k] = ss_ref.Z * xs .+ ss_ref.d .+ (Lh * randn(rng, T, n_obs))
        end
    end

    # Add back deterministic trends for periods T_obs+1 .. T_obs+h
    if result.trends !== nothing && result.spec isa _CompiledSpec
        tr_all = _trend_matrix(result.trends, result.spec.param_values, T_obs + h, T)
        tr_h = @view tr_all[:, (T_obs + 1):(T_obs + h)]
        pt_filt .+= tr_h
        for s in 1:n_draws
            sim_paths[s, :, :] .+= tr_h
        end
    end

    # Invert prefilter cleanly onto the raw observed scale
    pt_out = result.prefilter === nothing ? pt_filt : invert_prefilter(result.prefilter, pt_filt)
    for s in 1:n_draws
        if result.prefilter !== nothing
            sim_paths[s, :, :] .= invert_prefilter(result.prefilter, Matrix{T}(sim_paths[s, :, :]))
        end
    end

    q_vec = T.(_validate_quantiles(quantiles))
    q_arr = zeros(T, h, n_obs, length(q_vec))
    for j in 1:n_obs, k in 1:h
        col = @view sim_paths[:, j, k]
        for (iq, q) in enumerate(q_vec)
            q_arr[k, j, iq] = quantile(col, q)
        end
    end
    return (forecast=Matrix{T}(pt_out'), quantiles=q_arr, quantile_levels=q_vec,
            variables=string.(result.observables), horizon=h)
end

# =============================================================================
# Generalized implied_cg_slope(::AbstractStructuralSolution) & Economy Hooks
# =============================================================================

function _noisy_channel_cg_slope(info::NoisyChannel)
    H = info.H
    all(iszero, H) && return inv(1e-12)
    Sv = info.Sigma_v
    all(iszero, Sv) && return 0.0
    n = size(H, 2)
    # Effective average signal precision tr(H' * Sigma_v^{-1} * H) / n:
    # equals τ for NoisyChannel(; precision=τ) where H = [1;;], Sigma_v = [1/τ;;].
    prec_eff = Float64(tr(H' * (robust_inv(Sv) * H))) / n
    return 1.0 / max(prec_eff, 1e-12)
end

"""
    implied_cg_slope(sol::AbstractStructuralSolution; info=FullInformation()) -> Float64

Generalized population Coibion–Gorodnichenko (2015) forecast-error-on-revision
slope `β_CG`:
- `FullInformation()`: `0.0` (FIRE null)
- `CognitiveDiscounting(m)`: `(1 - m) / m`
- `StickyInformation(λ)`: `(1 - λ) / λ`
- `SimsKalmanSolution`: exact multivariate RI population slope (delegates to
  existing `implied_cg_slope(::SimsKalmanSolution)`).

# Keyword Arguments
- `info::AbstractInformationStructure=FullInformation()`: information-friction structure applied to evaluate the implied Coibion–Gorodnichenko slope.
- `channel::Union{Nothing,Symbol}=nothing`: optional named information channel selector when querying multi-channel [`GERISolution`](@ref) or [`DispersedInfoSolution`](@ref) results.
"""
function implied_cg_slope(sol::AbstractStructuralSolution;
                          info::AbstractInformationStructure=FullInformation())
    if info isa CognitiveDiscounting
        return (1.0 - info.m) / max(info.m, 1e-12)
    elseif info isa StickyInformation
        return (1.0 - info.lambda) / max(info.lambda, 1e-12)
    elseif info isa FullInformation
        return 0.0
    elseif info isa NoisyChannel
        return _noisy_channel_cg_slope(info)
    end
    return 0.0
end

function implied_cg_slope(sol::DSGESolution;
                          info::AbstractInformationStructure=FullInformation())
    if info isa CognitiveDiscounting
        return (1.0 - info.m) / max(info.m, 1e-12)
    elseif info isa StickyInformation
        return (1.0 - info.lambda) / max(info.lambda, 1e-12)
    elseif info isa NoisyChannel
        return _noisy_channel_cg_slope(info)
    end
    return 0.0
end

# Hooks called by bayes_estimation.jl / identification.jl when BayesianDSGE.spec isa Economy
function _bridge_likelihood_for_model(result::BayesianDSGE)
    if haskey(result.solver_kwargs, :estimation_problem)
        pl = PartitionedLikelihood(result.solver_kwargs.estimation_problem)
        return th -> pl(th)
    end
    throw(ArgumentError(
        "marginal_likelihood(method=:bridge): BayesianDSGE over $(typeof(result.spec)) has no attached EstimationProblem."))
end

function _reproduce_estimation_result(result::BayesianDSGE)
    if haskey(result.solver_kwargs, :estimation_problem)
        prob = result.solver_kwargs.estimation_problem
        m = result.manifest
        m === nothing && throw(ArgumentError(
            "reproduce: BayesianDSGE from EstimationProblem has no manifest attached."))
        s = m.settings
        meth = Symbol(get(s, "method", String(result.method)))
        if meth === :smc
            return estimate(prob, SMC(;
                n_smc=Int(get(s, "n_smc", size(result.theta_draws, 1))),
                n_mh_steps=Int(get(s, "n_mh_steps", 1)),
                ess_target=Float64(get(s, "ess_target", 0.5)),
                n_blocks=Int(get(s, "n_blocks", 1)),
                max_stages=Int(get(s, "max_stages", 500)),
                min_dphi=Float64(get(s, "min_dphi", 1e-10))); seed=m.seed)
        elseif meth === :smc2
            ns_raw = get(s, "n_screen", nothing)
            return estimate(prob, SMC2(;
                n_smc=Int(get(s, "n_smc", size(result.theta_draws, 1))),
                n_particles=Int(get(s, "n_particles", 200)),
                n_mh_steps=Int(get(s, "n_mh_steps", 1)),
                ess_target=Float64(get(s, "ess_target", 0.5)),
                n_blocks=Int(get(s, "n_blocks", 1)),
                delayed_acceptance=Bool(get(s, "delayed_acceptance", false)),
                n_screen=(ns_raw === nothing ? nothing : Int(ns_raw)),
                max_stages=Int(get(s, "max_stages", 500)),
                min_dphi=Float64(get(s, "min_dphi", 1e-10))); seed=m.seed)
        elseif meth === :hmc
            return estimate(prob, HMC(;
                n_draws=Int(get(s, "n_draws", size(result.theta_draws, 1))),
                burnin=Int(get(s, "burnin", 0)),
                n_chains=Int(get(s, "n_chains", result.n_chains)),
                step_size=Float64(get(s, "step_size", 0.0)),
                n_leapfrog=Int(get(s, "n_leapfrog", 10)),
                adapt_step_size=Bool(get(s, "adapt_step_size", true)),
                adapt_delta=Float64(get(s, "adapt_delta", 0.65)),
                mass_matrix=Symbol(get(s, "mass_matrix", "diagonal")),
                keep_burnin=Bool(get(s, "keep_burnin", false))); seed=m.seed)
        elseif meth === :nuts
            return estimate(prob, NUTS(;
                n_draws=Int(get(s, "n_draws", size(result.theta_draws, 1))),
                burnin=Int(get(s, "burnin", 0)),
                n_chains=Int(get(s, "n_chains", result.n_chains)),
                step_size=Float64(get(s, "step_size", 0.0)),
                adapt_delta=Float64(get(s, "adapt_delta", 0.8)),
                max_tree_depth=Int(get(s, "max_tree_depth", 10)),
                mass_matrix=Symbol(get(s, "mass_matrix", "diagonal")),
                keep_burnin=Bool(get(s, "keep_burnin", false))); seed=m.seed)
        else
            return estimate(prob, RWMH(;
                n_draws=Int(get(s, "n_draws", size(result.theta_draws, 1))),
                burnin=Int(get(s, "burnin", 0)),
                n_chains=Int(get(s, "n_chains", result.n_chains)),
                keep_burnin=Bool(get(s, "keep_burnin", false)),
                proposal=Symbol(get(s, "proposal", "adaptive")),
                proposal_scale=Float64(get(s, "proposal_scale", 0.05)),
                adapt_interval=Int(get(s, "adapt_interval", 100)),
                transform=Bool(get(s, "transform", true))); seed=m.seed)
        end
    end
    throw(ArgumentError("reproduce: cannot reproduce BayesianDSGE over $(typeof(result.spec))."))
end

function _learning_rate_subsample_fit(result::BayesianDSGE, sub::AbstractMatrix,
                                      theta0::AbstractVector, n_smc::Int, rng::AbstractRNG)
    if haskey(result.solver_kwargs, :estimation_problem)
        prob0 = result.solver_kwargs.estimation_problem
        sub_prob = EstimationProblem(prob0.model, prob0.observation, Matrix{Float64}(sub');
                                     priors=prob0.priors, solver=prob0.solver,
                                     theta0=theta0, param_names=prob0.param_names)
        return estimate(sub_prob, SMC(; n_smc=n_smc); rng=rng)
    end
    throw(ArgumentError("learning_rate_check: unsupported spec type $(typeof(result.spec))."))
end

function _build_solution_at_theta(econ::Economy, param_names::Vector{Symbol},
                                    theta::Vector{T}, observables::Vector{Symbol},
                                    measurement_error, solver::Symbol,
                                    solver_kwargs::NamedTuple;
                                    build_observation::Bool=true) where {T<:AbstractFloat}
    pdict = Dict{Symbol,Float64}(param_names[i] => Float64(theta[i]) for i in eachindex(param_names))
    econ_eff = _economy_with_params(econ, pdict)
    if haskey(solver_kwargs, :estimation_problem)
        prob = solver_kwargs.estimation_problem
        _, sol, comp = _solve_problem_at_theta(prob, theta)
        return sol, (build_observation ? comp.state_space : nothing)
    end
    slv = solver === :ssj ? SSJ() : (solver === :ri ? RationalInattention() : Perturbation(; order=1))
    ss_obj = steady_state(econ_eff)
    sol = solve(econ_eff, slv; ss=ss_obj)
    return sol, nothing
end

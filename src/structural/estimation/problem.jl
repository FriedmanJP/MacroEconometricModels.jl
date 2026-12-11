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
        weighting in (:identity, :diagonal, :optimal) || throw(ArgumentError(
            "IRFMatching: weighting must be :identity, :diagonal, or :optimal."))
        new(horizon, weighting, optimizer, max_iter)
    end
end

"""
    SMM(; n_sim=5, T_sim=500, n_lags=2, weighting=:two_step,
          optimizer=:nelder_mead, max_iter=500) <: AbstractEstimator

Simulated Method of Moments estimator for structural economies.

# Fields
- `n_sim::Int`: number of simulated paths averaged per objective evaluation (default `5`).
- `T_sim::Int`: length of each simulated time series (default `500`).
- `n_lags::Int`: number of autocovariance lags included in default moment targets (default `2`).
- `weighting::Symbol`: GMM weighting strategy (default `:two_step`).
- `optimizer::Symbol`: numerical optimization algorithm (default `:nelder_mead`).
- `max_iter::Int`: maximum number of optimizer iterations (default `500`).
"""
struct SMM <: AbstractEstimator
    n_sim::Int
    T_sim::Int
    n_lags::Int
    weighting::Symbol
    optimizer::Symbol
    max_iter::Int

    function SMM(; n_sim::Int=5, T_sim::Int=500, n_lags::Int=2,
                 weighting::Symbol=:two_step, optimizer::Symbol=:nelder_mead,
                 max_iter::Int=500)
        n_sim >= 1 || throw(ArgumentError("SMM: n_sim must be >= 1."))
        T_sim >= 10 || throw(ArgumentError("SMM: T_sim must be >= 10."))
        n_lags >= 0 || throw(ArgumentError("SMM: n_lags must be >= 0."))
        new(n_sim, T_sim, n_lags, weighting, optimizer, max_iter)
    end
end

"""
    AnalyticalGMM(; n_lags=2, weighting=:identity, optimizer=:lbfgs,
                    max_iter=500) <: AbstractEstimator

Analytical autocovariance GMM estimator using exact Lyapunov moments with zero
simulation noise.

# Fields
- `n_lags::Int`: number of autocovariance lags included in the analytical moment vector (default `2`).
- `weighting::Symbol`: GMM weighting matrix choice (default `:identity`).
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
        new_blocks = Tuple(_block_with_params(b, pdict) for b in econ.blocks)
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
        return Economy{typeof(new_blocks),Nothing}(econ.name, new_blocks, new_ir, nothing)
    end

    ce = _ensure_compiled(econ)
    θ_free = copy(ce.param_values[1:length(ce.partition.free_params)])
    for (i, pn) in enumerate(ce.partition.free_params)
        if haskey(pdict, pn)
            θ_free[i] = Float64(pdict[pn])
        end
    end
    θ_full = Float64.(_build_full_params(ce, θ_free))

    # Shallow copy of CompiledEconomy reusing exact TapeKernel & sparsity (ZERO recompilation!)
    ce_new = CompiledEconomy{typeof(ce.kernel)}(
        ce.ir, ce.lowered_ir, ce.original_endog, ce.endog, ce.exog,
        ce.is_auxiliary, ce.scale, ce.forward_indices, ce.max_lag, ce.max_lead,
        ce.partition, ce.sparsity, θ_full, ce.param_index, ce.endog_index,
        ce.exog_index, ce.information, ce.expectation_aux, ce.kernel,
        ce.derived_kernel, ce.derived_target_indices, ce.ss_override_kernel,
        ce.ss_override_var_indices, ce.optimize, ce.foc_labels)
    return Economy{typeof(econ.blocks),typeof(ce_new)}(econ.name, econ.blocks, econ.ir, ce_new)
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
    return EquationBlock(new_ir)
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
    else
        # Multi-block HA Economy or legacy _CompiledSpec: obs params -> θ_obs, others -> θ_ss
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

    return EstimationProblem{Float64,typeof(model),typeof(obs_model),typeof(prior_spec),typeof(slv)}(
        model, obs_model, bound.data, data, bound.dates,
        prior_spec, moments, bound.prefilter, slv, th0, pnames, part,
        ri_param_builder, ri_estimate_param)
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

"""
    _solve_sylvester_general(P, F_lead, G1, R) -> dG1

Solve the linear matrix equation `P * X + F_lead * X * G1 = R` for `X = dG1`
(the exact Fréchet derivative of the first-order RE transition matrix `G1`
satisfying `(F_lead * G1 + F_cur) * G1 + F_lag = 0`). Uses exact Kronecker
LU for small systems (`n <= 24`) and Schur-triangular back-substitution for
larger systems.
"""
function _solve_sylvester_general(P::Matrix{Float64}, F_lead::Matrix{Float64},
                                  G1::Matrix{Float64}, R::Matrix{Float64})
    n = size(P, 1)
    # Transform to X + A * X * B = C where A = P \ F_lead, B = G1, C = P \ R
    P_fact = lu(P)
    A = P_fact \ F_lead
    C = P_fact \ R
    if n <= 24
        # (I_{n^2} + B' ⊗ A) vec(X) = vec(C)
        M = Matrix{Float64}(I, n * n, n * n) + kron(Matrix{Float64}(G1'), A)
        return reshape(M \ vec(C), n, n)
    end
    # Complex Schur decomposition of A and G1' for O(n^3) direct solve
    SA = schur(ComplexF64.(A))
    SB = schur(ComplexF64.(G1))
    TA, UA = SA.T, SA.Z
    TB, UB = SB.T, SB.Z
    # Y + TA * Y * TB = UA' * C * UB, with X = real(UA * Y * UB')
    RHS = UA' * ComplexF64.(C) * UB
    Y = zeros(ComplexF64, n, n)
    rhs_col = Vector{ComplexF64}(undef, n)
    In = Matrix{ComplexF64}(I, n, n)
    for j in 1:n
        copyto!(rhs_col, view(RHS, :, j))
        for k in 1:(j - 1)
            bkj = TB[k, j]
            iszero(bkj) && continue
            rhs_col .-= bkj .* (TA * view(Y, :, k))
        end
        # (I + TB[j,j] * TA) * Y[:, j] = rhs_col (upper-triangular!)
        Y[:, j] = UpperTriangular(In + TB[j, j] * TA) \ rhs_col
    end
    return real.(UA * Y * UB')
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
    # Compute Jacobian of residual w.r.t. z = [y_t; y_lag; y_lead; ε] evaluated at Dual (y_ss_d, θ_full_d)!
    # Using nested ForwardDiff on z with outer Dual D in (y_ss_d, θ_full_d) gives EXACT second derivatives!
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

    # Step 3: Implicit differentiation of (J_lead * G1 + J_cur) * G1 + J_lag = 0
    P0 = J_lead0 * G1_0 + J_cur0
    P0_fact = lu(P0; check=false)
    issuccess(P0_fact) || return nothing
    M_unit0 = -(P0_fact \ J_shk0)
    G1_sq = G1_0 * G1_0

    dG1_list = Vector{Matrix{Float64}}(undef, N)
    dM_unit_list = Vector{Matrix{Float64}}(undef, N)
    for k in 1:N
        dJc = Float64.(ForwardDiff.partials.(J_cur_d, k))
        dJl = Float64.(ForwardDiff.partials.(J_lag_d, k))
        dJld = Float64.(ForwardDiff.partials.(J_lead_d, k))
        dJs = Float64.(ForwardDiff.partials.(J_shk_d, k))

        rhs_G = -(dJld * G1_sq + dJc * G1_0 + dJl)
        dG1_k = _solve_sylvester_general(P0, J_lead0, G1_0, rhs_G)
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

# =============================================================================
# Partitioned High-Performance Likelihood Evaluator
# =============================================================================

mutable struct _PartitionCache
    last_ss_key::Union{Nothing,Vector{Float64}}
    last_ss::Any
    last_dyn_key::Union{Nothing,Vector{Float64}}
    last_sol::Any
    last_unit_impact::Union{Nothing,Matrix{Float64}}
end

"""
    PartitionedLikelihood{P<:EstimationProblem}

Thread-safe callable likelihood evaluator `ll(θ) -> log p(Y | θ)` wiring
`EconomyIR`'s static parameter partition `(θ_ss | θ_dyn | θ_shock | θ_obs)`:
- Skips steady-state solves when only `(θ_dyn, θ_shock, θ_obs)` change
  (including RI/behavioral parameters `κ, ω, λ, m`).
- Skips RE/SSJ/RI solves when only `(θ_shock, θ_obs)` change.
- Warm-starts steady states from the last converged solution when `θ_ss` moves.
- Uses exact `ForwardDiff` AD via `_economy_ad_base_ss` +
  `_kalman_loglikelihood_generic` whenever `θ` is a `Vector{<:ForwardDiff.Dual}`!

# Fields
- `prob::P`: underlying [`EstimationProblem`](@ref).
- `cache::Base.Lockable{_PartitionCache,ReentrantLock}`: thread-safe partition cache storing last steady state and dynamic solution.
- `ss_solves::Threads.Atomic{Int}`: cumulative count of steady-state solves performed.
- `dyn_solves::Threads.Atomic{Int}`: cumulative count of dynamic RE/SSJ/RI solves performed.
- `total_evals::Threads.Atomic{Int}`: total number of likelihood evaluations performed.
- `failures::Threads.Atomic{Int}`: count of failed or non-finite likelihood evaluations.
"""
struct PartitionedLikelihood{P<:EstimationProblem}
    prob::P
    cache::Base.Lockable{_PartitionCache,ReentrantLock}
    ss_solves::Threads.Atomic{Int}
    dyn_solves::Threads.Atomic{Int}
    total_evals::Threads.Atomic{Int}
    failures::Threads.Atomic{Int}
end

function PartitionedLikelihood(prob::P) where {P<:EstimationProblem}
    c = Base.Lockable(_PartitionCache(nothing, nothing, nothing, nothing, nothing), ReentrantLock())
    return PartitionedLikelihood{P}(
        prob, c, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))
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

function (pl::PartitionedLikelihood)(theta::AbstractVector{S}) where {S<:Real}
    Threads.atomic_add!(pl.total_evals, 1)
    prob = pl.prob
    pnames = prob.param_names
    length(theta) == length(pnames) || throw(DimensionMismatch(
        "PartitionedLikelihood: expected $(length(pnames)) parameters, got $(length(theta))."))

    # Exact Dual AD path for flat RA Economy (Perturbation order 1)
    if S <: ForwardDiff.Dual && prob.model isa Economy &&
       !_economy_is_multi_block_dag(prob.model) && !_has_ri_spec(prob.model) &&
       (prob.solver isa Perturbation && prob.solver.order == 1)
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

    try
        sol = nothing
        econ_eff = prob.model

        if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
            ss_key = Float64[theta_f[i] for i in part.ss_idx]
            dyn_key = Float64[theta_f[i] for i in vcat(part.ss_idx, part.dyn_idx)]
            econ_eff = _economy_with_params(prob.model, pdict)
            ce_eff = _ensure_compiled(econ_eff)

            # Check partition cache under lock
            cached_ss, cached_sol, cached_unit = @lock pl.cache begin
                c = pl.cache[]
                ss_hit = (c.last_ss !== nothing && c.last_ss_key == ss_key) ? c.last_ss : nothing
                dyn_hit = (c.last_sol !== nothing && c.last_dyn_key == dyn_key) ? c.last_sol : nothing
                (ss_hit, dyn_hit, c.last_unit_impact)
            end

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
                    # Reuse cached steady-state values with updated free parameter vector (ZERO SS solve!)
                    EconomySteadyState{Float64,typeof(econ_eff)}(
                        cached_ss.values, cached_ss.original,
                        copy(ce_eff.param_values[1:length(ce_eff.partition.free_params)]), cached_ss.residual_norm,
                        cached_ss.converged, econ_eff)
                else
                    Threads.atomic_add!(pl.ss_solves, 1)
                    guess = @lock pl.cache begin
                        pl.cache[].last_ss isa EconomySteadyState ? pl.cache[].last_ss.values : nothing
                    end
                    steady_state(econ_eff; initial_guess=guess)
                end

                Threads.atomic_add!(pl.dyn_solves, 1)
                sol = solve(econ_eff, prob.solver; ss=ss_obj)

                # Cache unit-shock impact matrix for θ_shock-only skipping on DSGESolution (#1052).
                # Recover unit_imp directly from sol.impact / L_eps when L_eps is well-conditioned,
                # falling back to sparse-colored dynamic Jacobians only when L_eps is singular.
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

                @lock pl.cache begin
                    c = pl.cache[]
                    c.last_ss_key = copy(ss_key)
                    c.last_ss = ss_obj
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                    c.last_unit_impact = unit_imp
                end
            end

        elseif prob.model isa Economy
            # Multi-block / HA Economy
            ss_key = Float64[theta_f[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
            econ_eff = _economy_with_params(prob.model, pdict)
            cached_sol = @lock pl.cache begin
                c = pl.cache[]
                (c.last_sol !== nothing && c.last_dyn_key == ss_key) ? c.last_sol : nothing
            end
            if cached_sol !== nothing
                sol = cached_sol
            else
                Threads.atomic_add!(pl.ss_solves, 1)
                Threads.atomic_add!(pl.dyn_solves, 1)
                ss_obj = steady_state(econ_eff; params=pdict)
                sol = solve(econ_eff, prob.solver; ss=ss_obj, params=pdict)
                @lock pl.cache begin
                    c = pl.cache[]
                    c.last_ss_key = copy(ss_key)
                    c.last_ss = ss_obj
                    c.last_dyn_key = copy(ss_key)
                    c.last_sol = sol
                end
            end

        elseif prob.model isa RationalInattentionProblem
            dyn_key = Float64[theta_f[i] for i in part.dyn_idx]
            cached_sol = @lock pl.cache begin
                c = pl.cache[]
                (c.last_sol !== nothing && c.last_dyn_key == dyn_key) ? c.last_sol : nothing
            end
            if cached_sol !== nothing
                sol = cached_sol
            else
                Threads.atomic_add!(pl.dyn_solves, 1)
                rp = _update_ri_problem(prob.model, pnames, theta_f,
                                        prob.ri_estimate_param, prob.ri_param_builder)
                sol = solve_ri_kalman(rp)
                @lock pl.cache begin
                    c = pl.cache[]
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                end
            end

        elseif prob.model isa _CompiledSpec
            dyn_key = Float64[theta_f[i] for i in vcat(part.ss_idx, part.dyn_idx, part.shock_idx)]
            cached_sol = @lock pl.cache begin
                c = pl.cache[]
                (c.last_sol !== nothing && c.last_dyn_key == dyn_key) ? c.last_sol : nothing
            end
            if cached_sol !== nothing
                sol = cached_sol
            else
                Threads.atomic_add!(pl.ss_solves, 1)
                Threads.atomic_add!(pl.dyn_solves, 1)
                if _spec_has_household(prob.model)
                    ns = _update_ha_params(prob.model, pnames, theta_f)
                    sol = solve(ns; method=:ssj,
                                T_horizon=(prob.solver isa SSJ ? prob.solver.T_horizon : 40),
                                n_reduced=(prob.solver isa SSJ ? prob.solver.n_reduced : 10))
                else
                    npv = copy(prob.model.param_values)
                    for (i, pn) in enumerate(pnames)
                        haskey(npv, pn) && (npv[pn] = theta_f[i])
                    end
                    ns = compute_steady_state(_respec(prob.model, npv))
                    sol = solve(ns; method=:gensys)
                end
                @lock pl.cache begin
                    c = pl.cache[]
                    c.last_dyn_key = copy(dyn_key)
                    c.last_sol = sol
                end
            end
        end

        sol === nothing && (Threads.atomic_add!(pl.failures, 1); return Float64(-Inf))
        if (sol isa DSGESolution || sol isa HADSGESolution || sol isa StickyInfoSolution ||
            sol isa GERISolution || sol isa DispersedInfoSolution) && !is_determined(sol)
            Threads.atomic_add!(pl.failures, 1)
            return Float64(-Inf)
        end

        if sol isa StickyInfoSolution && prob.solver isa StickyInfo && prob.solver.likelihood === :whittle
            ll = whittle_loglikelihood(sol, prob.observation, prob.data;
                                       theta_obs=pdict, econ=econ_eff)
        else
            comp = compile_observation(prob.observation, sol, pdict;
                                       T_obs=T_obs, econ=econ_eff, data=prob.data)
            data_eff = comp.trend_mat === nothing ? prob.data : (prob.data .- comp.trend_mat)
            ll = _kalman_loglikelihood(comp.state_space, Matrix{Float64}(data_eff))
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
            sol = solve(econ_eff, prob.solver; ss=ss_obj, params=pdict)
        else
            ss_obj = steady_state(econ_eff)
            sol = solve(econ_eff, prob.solver; ss=ss_obj)
        end
        comp = compile_observation(prob.observation, sol, pdict;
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
                        T_horizon=(prob.solver isa SSJ ? prob.solver.T_horizon : 40),
                        n_reduced=(prob.solver isa SSJ ? prob.solver.n_reduced : 10))
        else
            npv = copy(prob.model.param_values)
            for (i, pn) in enumerate(pnames)
                haskey(npv, pn) && (npv[pn] = Float64(theta[i]))
            end
            ns = compute_steady_state(_respec(prob.model, npv))
            sol = solve(ns; method=:gensys)
        end
        comp = compile_observation(prob.observation, sol, pdict;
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
    for (i, pn) in enumerate(prob.param_names)
        if pn in (:kappa, :capacity, :omega)
            lb[i] = 1e-6
            ub[i] = Inf # Lifted capacity ceiling (#1000)
        elseif startswith(string(pn), "sigma") || startswith(string(pn), "sd_")
            lb[i] = 1e-6
            ub[i] = Inf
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
        lp = prob.priors === nothing ? zero(S) : logprior(prob.priors, theta)
        isfinite(ForwardDiff.value(lp)) || return S(-penalty)
        ll = pl(theta)
        isfinite(ForwardDiff.value(ll)) || return S(-penalty)
        return ll + lp
    end

    theta_start = copy(prob.theta0)
    for i in 1:d
        span = isfinite(lb[i]) && isfinite(ub[i]) ? ub[i] - lb[i] : 1.0
        margin = 1e-6 * span
        isfinite(lb[i]) && theta_start[i] <= lb[i] && (theta_start[i] = lb[i] + margin)
        isfinite(ub[i]) && theta_start[i] >= ub[i] && (theta_start[i] = ub[i] - margin)
    end

    local res, theta_star
    if transform && any(i -> isfinite(lb[i]) || isfinite(ub[i]), 1:d)
        pt = ParameterTransform(lb, ub)
        phi0 = to_unconstrained(pt, theta_start)
        obj_phi = phi -> -logpost(to_constrained(pt, phi))
        res = _minimize_unconstrained(obj_phi, phi0; method=optimizer, ad=:auto,
                                      f_reltol=Float64(f_reltol), iterations=max_iter)
        theta_star = to_constrained(pt, res.minimizer)
    else
        obj = theta -> -logpost(theta)
        res = _minimize_unconstrained(obj, theta_start; method=optimizer, ad=:auto,
                                      f_reltol=Float64(f_reltol), iterations=max_iter)
        theta_star = Float64.(res.minimizer)
    end

    ll_star = pl(theta_star)
    lpost_star = logpost(theta_star)
    negpost = theta -> -logpost(theta)

    # Exact ForwardDiff Hessian when Dual path succeeds (e.g. flat RA Economy), else central FD
    H = try
        ForwardDiff.hessian(negpost, theta_star)
    catch
        _numerical_hessian(negpost, theta_star; eps_step=1e-4, threaded=false)
    end
    H = Matrix{Float64}((H + H') / 2)
    Hh = Hermitian(H)
    local inv_H, laplace_ml
    if all(isfinite, H) && isposdef(Hh)
        inv_H = Matrix{Float64}(robust_inv(Hh))
        laplace_ml = lpost_star + d / 2 * log(2 * pi) - logdet_safe(H) / 2
    else
        diag_fb = [isfinite(H[i, i]) && H[i, i] > 0 ? 1.0 / H[i, i] : 1.0 for i in 1:d]
        inv_H = Matrix{Float64}(Diagonal(diag_fb))
        laplace_ml = NaN
    end
    return PosteriorMode{Float64}(theta_star, inv_H, H, lpost_star, ll_star,
                                  laplace_ml, copy(prob.param_names),
                                  res.converged, res.iterations)
end

"""
    estimate(prob::EstimationProblem, algo::AbstractEstimator; rng=..., seed=..., kwargs...)

Unified estimation verb dispatching on the typed estimator `algo`:
- [`MLE`](@ref): maximum likelihood / posterior mode (plus boundary-mixture
  `½ χ²(0) + ½ χ²(1)` LR test against FIRE on RI problems)
- [`SMC`](@ref) / [`SMC2`](@ref) / [`RWMH`](@ref): Bayesian posterior sampling
  returning [`BayesianDSGE`](@ref)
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
        se = [pm.inv_hessian[i, i] > 0 ? sqrt(pm.inv_hessian[i, i]) : NaN for i in 1:k]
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
                                  manifest=nothing)
    ps = _prior_for_prob(prob)
    dp = isempty(ps.joints) ? to_dsge_prior(ps) :
         DSGEPrior{Float64}(copy(ps.param_names),
                            Distribution[d === nothing ? Normal(0.0, 1.0) : d for d in ps.marginals],
                            copy(ps.lower), copy(ps.upper))
    theta_mean = vec(mean(draws; dims=1))
    best_idx = argmax(log_post)
    theta_best = vec(draws[best_idx, :])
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
        catch
        end
    end
    sol_res === nothing && throw(ConvergenceError(
        "estimate: neither posterior mean nor highest-posterior draw solved cleanly.";
        iters=size(draws, 1)))
    solver_sym = prob.solver isa SSJ ? :ssj :
                 (prob.solver isa RationalInattention ? :ri :
                  (prob.solver isa Perturbation ? :perturbation : :gensys))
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

function Distributions.estimate(prob::EstimationProblem, algo::SMC;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    pl = PartitionedLikelihood(prob)
    ll_fn = th -> pl(th)

    # Support BOTH independent and joint PriorSpec via generic _smc_from_likelihood
    dp = isempty(ps.joints) ? to_dsge_prior(ps) :
         DSGEPrior{Float64}(copy(ps.param_names),
                            Distribution[d === nothing ? Normal(0.0, 1.0) : d for d in ps.marginals],
                            copy(ps.lower), copy(ps.upper))
    if isempty(ps.joints)
        state = _smc_from_likelihood(ll_fn, copy(prob.param_names), dp, copy(prob.theta0);
                                     n_smc=algo.n_smc, n_mh_steps=algo.n_mh_steps,
                                     ess_target=algo.ess_target, n_blocks=algo.n_blocks,
                                     max_stages=algo.max_stages, min_dphi=algo.min_dphi,
                                     rng=rng_eff)
        draws = Matrix{Float64}(state.theta_particles')
        log_post = state.log_likelihoods .+ state.log_priors
        acc = isempty(state.acceptance_rates) ? 0.0 : last(state.acceptance_rates)
        return _build_prob_bayes_result(prob, draws, log_post, state.log_marginal_likelihood,
                                        :smc, acc, state.ess_history, state.phi_schedule, pl)
    else
        # Joint-prior SMC: fold joint prior correction into effective likelihood over independent base
        base_lp = th -> _log_prior(th, dp)
        eff_ll = th -> begin
            jp = logprior(ps, th)
            isfinite(jp) || return -Inf
            ll_v = ll_fn(th)
            isfinite(ll_v) || return -Inf
            return ll_v + jp - base_lp(th)
        end
        state = _smc_from_likelihood(eff_ll, copy(prob.param_names), dp, copy(prob.theta0);
                                     n_smc=algo.n_smc, n_mh_steps=algo.n_mh_steps,
                                     ess_target=algo.ess_target, n_blocks=algo.n_blocks,
                                     max_stages=algo.max_stages, min_dphi=algo.min_dphi,
                                     rng=rng_eff)
        draws = Matrix{Float64}(state.theta_particles')
        log_post = Float64[ll_fn(vec(draws[i, :])) + logprior(ps, vec(draws[i, :])) for i in 1:size(draws, 1)]
        acc = isempty(state.acceptance_rates) ? 0.0 : last(state.acceptance_rates)
        return _build_prob_bayes_result(prob, draws, log_post, state.log_marginal_likelihood,
                                        :smc, acc, state.ess_history, state.phi_schedule, pl)
    end
end

function Distributions.estimate(prob::EstimationProblem, algo::RWMH;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    pl = PartitionedLikelihood(prob)
    d = length(prob.param_names)

    theta_init = copy(prob.theta0)
    init_cov = (algo.proposal_scale^2) * Matrix{Float64}(I, d, d)
    if algo.proposal === :mode
        pm = estimate_mode(prob; transform=algo.transform)
        theta_init = pm.mode
        c2 = 2.38^2 / d
        init_cov = c2 .* pm.inv_hessian
        if algo.transform
            y_m = to_unconstrained(ps.transform, pm.mode)
            D_m = transform_jacobian(ps.transform, y_m)
            Dinv = Diagonal([D_m[i, i] != 0 ? 1.0 / D_m[i, i] : 1.0 for i in 1:d])
            init_cov = Matrix{Float64}(Dinv * init_cov * Dinv)
        end
    end

    function _run_one_chain(c_rng::AbstractRNG, perturb::Bool)
        th_cur = copy(theta_init)
        for i in 1:d
            lo, hi = ps.lower[i], ps.upper[i]
            span = isfinite(lo) && isfinite(hi) ? hi - lo : 1.0
            margin = 1e-6 * span
            isfinite(lo) && th_cur[i] <= lo && (th_cur[i] = lo + margin)
            isfinite(hi) && th_cur[i] >= hi && (th_cur[i] = hi - margin)
        end
        if perturb
            for _ in 1:30
                cand = th_cur .+ max(algo.proposal_scale, 0.01) .* randn(c_rng, d)
                if isfinite(logprior(ps, cand)) && isfinite(pl(cand))
                    th_cur = cand
                    break
                end
            end
        end
        ll_cur = pl(th_cur)
        lp_cur = logprior(ps, th_cur)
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
                ll_star = pl(th_star)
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

    local all_draws, all_lp, acc_rate
    if algo.n_chains == 1
        all_draws, all_lp, acc_rate = _run_one_chain(rng_eff, false)
    else
        seeds = rand(rng_eff, UInt64, algo.n_chains)
        cd = Vector{Matrix{Float64}}(undef, algo.n_chains)
        cl = Vector{Vector{Float64}}(undef, algo.n_chains)
        ca = Vector{Float64}(undef, algo.n_chains)
        _parallel_for(algo.n_chains) do c
            d_c, l_c, a_c = _run_one_chain(Xoshiro(seeds[c]), c > 1)
            cd[c] = d_c
            cl[c] = l_c
            ca[c] = a_c
        end
        all_draws = reduce(vcat, cd)
        all_lp = reduce(vcat, cl)
        acc_rate = mean(ca)
    end
    log_ml = _geweke_mhm(all_draws, all_lp)
    return _build_prob_bayes_result(prob, all_draws, all_lp, log_ml, :rwmh,
                                    acc_rate, Float64[], Float64[], pl;
                                    n_chains=algo.n_chains)
end

function Distributions.estimate(prob::EstimationProblem, algo::SMC2;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    # Require strictly positive measurement error on SMC2 particle filter (#1000)
    _, _, comp0 = _solve_problem_at_theta(prob, prob.theta0)
    if all(iszero, comp0.H) || !isposdef(Symmetric(Matrix{Float64}(comp0.H)))
        throw(ArgumentError(
            "estimate(prob, SMC2()): particle filter requires strictly positive-definite H (measurement error) even when n_obs <= n_exog."))
    end
    if prob.model isa _CompiledSpec
        priors_d = Dict{Symbol,Distribution}(ps.param_names[i] => ps.marginals[i] for i in eachindex(ps.param_names))
        me = sqrt.(diag(comp0.H))
        return estimate_dsge_bayes(prob.model, Matrix{Float64}(prob.data'), prob.theta0;
                                   priors=priors_d, method=:smc2,
                                   observables=prob.observation.obs_names,
                                   measurement_error=me,
                                   n_smc=algo.n_smc, n_particles=algo.n_particles,
                                   n_mh_steps=algo.n_mh_steps, ess_target=algo.ess_target,
                                   n_blocks=algo.n_blocks,
                                   delayed_acceptance=algo.delayed_acceptance,
                                   n_screen=algo.n_screen,
                                   max_stages=algo.max_stages, min_dphi=algo.min_dphi,
                                   rng=rng_eff)
    end
    # Economy -> _CompiledSpec adapter for nonlinear Perturbation/Projection SMC2
    if prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
        ss0 = steady_state(prob.model)
        spec0 = _economy_to_compiled_spec(prob.model, ss0)
        priors_d = Dict{Symbol,Distribution}(ps.param_names[i] => ps.marginals[i] for i in eachindex(ps.param_names))
        me = sqrt.(diag(comp0.H))
        slv_sym = prob.solver isa Perturbation ? :perturbation :
                  (prob.solver isa Projection ? :projection : :gensys)
        slv_kw = prob.solver isa Perturbation ? (order=prob.solver.order,) : NamedTuple()
        return estimate_dsge_bayes(spec0, Matrix{Float64}(prob.data'), prob.theta0;
                                   priors=priors_d, method=:smc2,
                                   observables=prob.observation.obs_names,
                                   measurement_error=me,
                                   solver=slv_sym, solver_kwargs=slv_kw,
                                   n_smc=algo.n_smc, n_particles=algo.n_particles,
                                   n_mh_steps=algo.n_mh_steps, ess_target=algo.ess_target,
                                   n_blocks=algo.n_blocks,
                                   delayed_acceptance=algo.delayed_acceptance,
                                   n_screen=algo.n_screen,
                                   max_stages=algo.max_stages, min_dphi=algo.min_dphi,
                                   rng=rng_eff)
    end
    throw(SpecificationError(
        "estimate(prob, SMC2()): SMC² requires a flat RA Economy or _CompiledSpec.";
        context="estimate"))
end

function Distributions.estimate(prob::EstimationProblem, algo::DSGEVAR;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    ps = _prior_for_prob(prob)
    Y_Tn = Matrix{Float64}(prob.data') # T × n_obs
    dp = to_dsge_prior(ps)
    if prob.model isa _CompiledSpec
        return estimate_dsge_var(prob.model, Y_Tn, algo.p;
                                 priors=dp, lambda=algo.lambda, method=algo.method,
                                 observables=prob.observation.obs_names,
                                 include_intercept=algo.include_intercept,
                                 measurement_jitter=algo.measurement_jitter,
                                 n_draws=algo.n_draws, burnin=algo.burnin,
                                 n_particles=algo.n_particles, step_scale=algo.step_scale,
                                 rng=rng_eff)
    elseif prob.model isa Economy && !_economy_is_multi_block_dag(prob.model)
        ss0 = steady_state(prob.model)
        spec0 = _economy_to_compiled_spec(prob.model, ss0)
        return estimate_dsge_var(spec0, Y_Tn, algo.p;
                                 priors=dp, lambda=algo.lambda, method=algo.method,
                                 observables=prob.observation.obs_names,
                                 include_intercept=algo.include_intercept,
                                 measurement_jitter=algo.measurement_jitter,
                                 n_draws=algo.n_draws, burnin=algo.burnin,
                                 n_particles=algo.n_particles, step_scale=algo.step_scale,
                                 rng=rng_eff)
    else
        # Multi-block / HA Economy or RI: compute DSGE-VAR posterior directly via to_abcd(prob)
        abcd0 = to_abcd(prob; theta=prob.theta0)
        return estimate_dsge_var(abcd0, Y_Tn, algo.p;
                                 lambda=algo.lambda,
                                 include_intercept=algo.include_intercept,
                                 measurement_jitter=algo.measurement_jitter,
                                 n_draws=algo.n_draws, rng=rng_eff)
    end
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

function _sample_autocov_moments(data::Matrix{Float64}, n_lags::Int)
    n_obs, T_obs = size(data)
    mu = vec(mean(data; dims=2))
    Xc = data .- mu
    moms = Float64[]
    G0 = (Xc * Xc') / T_obs
    for j in 1:n_obs, i in j:n_obs
        push!(moms, G0[i, j])
    end
    for k in 1:n_lags
        Gk = (Xc[:, (k + 1):end] * Xc[:, 1:(end - k)]') / T_obs
        for j in 1:n_obs, i in 1:n_obs
            push!(moms, Gk[i, j])
        end
    end
    return moms
end

function _estimate_frequentist_gmm(prob::EstimationProblem,
                                   target_m::Vector{Float64},
                                   model_moment_fn::Function,
                                   method_sym::Symbol,
                                   optimizer::Symbol,
                                   max_iter::Int)
    d = length(prob.param_names)
    m_dim = length(target_m)
    W = Matrix{Float64}(I, m_dim, m_dim)
    lb, ub = _problem_bounds(prob)
    has_b = any(i -> isfinite(lb[i]) || isfinite(ub[i]), 1:d)
    pt = has_b ? ParameterTransform(lb, ub) : nothing

    function obj_theta(th::AbstractVector{S}) where {S<:Real}
        mt = try
            model_moment_fn(th)
        catch
            nothing
        end
        mt === nothing && return S(1e12)
        diff = mt .- target_m
        val = dot(diff, W * diff)
        return isfinite(ForwardDiff.value(val)) ? val : S(1e12)
    end

    th0 = copy(prob.theta0)
    for i in 1:d
        span = isfinite(lb[i]) && isfinite(ub[i]) ? ub[i] - lb[i] : 1.0
        isfinite(lb[i]) && th0[i] <= lb[i] && (th0[i] = lb[i] + 1e-6 * span)
        isfinite(ub[i]) && th0[i] >= ub[i] && (th0[i] = ub[i] - 1e-6 * span)
    end

    local res, th_hat
    if has_b
        phi0 = to_unconstrained(pt, th0)
        res = _minimize_unconstrained(phi -> obj_theta(to_constrained(pt, phi)), phi0;
                                      method=optimizer, ad=:auto, iterations=max_iter)
        th_hat = to_constrained(pt, res.minimizer)
    else
        res = _minimize_unconstrained(obj_theta, th0; method=optimizer, ad=:auto,
                                      iterations=max_iter)
        th_hat = Float64.(res.minimizer)
    end

    # Compute numerical/AD Jacobian of moments for asymptotic VCV
    J = try
        ForwardDiff.jacobian(model_moment_fn, th_hat)
    catch
        step = 1e-5 * max(1.0, maximum(abs, th_hat))
        numerical_gradient(th -> Float64.(model_moment_fn(th)), th_hat; step=step)
    end
    T_obs = size(prob.data, 2)
    m_hat = Float64.(model_moment_fn(th_hat))
    g_hat = m_hat .- target_m
    JtWJ = J' * W * J
    vcov_mat = try
        Matrix{Float64}(robust_inv(JtWJ) ./ T_obs)
    catch
        Matrix{Float64}(I, d, d) ./ T_obs
    end
    J_stat = T_obs * dot(g_hat, W * g_hat)
    df = max(0, m_dim - d)
    J_pval = df > 0 ? ccdf(Chisq(df), max(J_stat, 0.0)) : NaN
    _, sol_hat, _ = _solve_problem_at_theta(prob, th_hat)
    sol_dsge = sol_hat isa DSGESolution ? sol_hat :
               (sol_hat isa HADSGESolution ? sol_hat.linear_solution : nothing)
    if sol_dsge === nothing
        # Wrap into a lightweight DSGESolution for DSGEEstimation container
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
            Function[_zfn for _ in 1:ny], 0, Int[], zeros(Float64, ny))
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
        J_stat, J_pval, sol_dsge, res.converged, sol_dsge.spec)
end

function Distributions.estimate(prob::EstimationProblem, algo::AnalyticalGMM;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    target_m = prob.moments isa AbstractVector ? Float64.(prob.moments) :
               _sample_autocov_moments(prob.data, algo.n_lags)
    mfn = th -> _extract_moments_at_theta(prob, th, algo.n_lags)
    return _estimate_frequentist_gmm(prob, target_m, mfn, :analytical_gmm, algo.optimizer, algo.max_iter)
end

function Distributions.estimate(prob::EstimationProblem, algo::IRFMatching;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    target_irf = if prob.moments isa ImpulseResponse
        vec(Float64.(prob.moments.values[1:min(algo.horizon, size(prob.moments.values, 1)), :, :]))
    elseif prob.moments isa AbstractArray
        vec(Float64.(prob.moments))
    else
        # Fallback: match lag-0..horizon autocovariance impulse profile of the data
        _sample_autocov_moments(prob.data, min(algo.horizon, 4))
    end
    if prob.moments === nothing
        mfn = th -> _extract_moments_at_theta(prob, th, min(algo.horizon, 4))
    else
        H = algo.horizon
        mfn = th -> begin
            _, sol, comp = _solve_problem_at_theta(prob, Float64.(th))
            n_obs = size(comp.Z, 1)
            n_shk = size(comp.impact, 2)
            vals = zeros(Float64, H, n_obs, n_shk)
            X = comp.impact
            for h in 1:H
                vals[h, :, :] = comp.Z * X
                X = comp.G1 * X
            end
            vec(vals)
        end
    end
    return _estimate_frequentist_gmm(prob, target_irf, mfn, :irf_matching, algo.optimizer, algo.max_iter)
end

function Distributions.estimate(prob::EstimationProblem, algo::SMM;
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Nothing,Integer}=nothing)
    rng_eff = _resolve_repro_rng(rng, seed)
    target_m = prob.moments isa AbstractVector ? Float64.(prob.moments) :
               _sample_autocov_moments(prob.data, algo.n_lags)
    # Common random numbers for smooth SMM objective (zero global RNG)
    _, _, comp0 = _solve_problem_at_theta(prob, prob.theta0)
    n_shk = size(comp0.impact, 2)
    n_obs = size(comp0.Z, 1)
    crn_shocks = [randn(rng_eff, n_shk, algo.T_sim) for _ in 1:algo.n_sim]
    crn_me = [randn(rng_eff, n_obs, algo.T_sim) for _ in 1:algo.n_sim]

    function sim_mfn(th::AbstractVector)
        _, sol, comp = _solve_problem_at_theta(prob, Float64.(th))
        if (sol isa DSGESolution || sol isa HADSGESolution) && !is_determined(sol)
            return nothing
        end
        G1, B, Z, d_v, H_m, Q_m = comp.G1, comp.impact, comp.Z, comp.d, comp.H, comp.Q
        Lq = all(iszero, Q_m) ? zeros(Float64, n_shk, n_shk) :
             Matrix{Float64}(safe_cholesky(0.5 * (Q_m + Q_m'); silent=true))
        Lh = all(iszero, H_m) ? zeros(Float64, n_obs, n_obs) :
             Matrix{Float64}(safe_cholesky(0.5 * (H_m + H_m'); silent=true))
        n_st = size(G1, 1)
        acc = zeros(Float64, length(target_m))
        for s in 1:algo.n_sim
            Y_sim = Matrix{Float64}(undef, n_obs, algo.T_sim)
            x = zeros(Float64, n_st)
            sh = Lq * crn_shocks[s]
            me = Lh * crn_me[s]
            for t in 1:algo.T_sim
                x = G1 * x + B * @view(sh[:, t])
                Y_sim[:, t] = Z * x .+ d_v .+ @view(me[:, t])
            end
            acc .+= _sample_autocov_moments(Y_sim, algo.n_lags)
        end
        return acc ./ algo.n_sim
    end
    return _estimate_frequentist_gmm(prob, target_m, sim_mfn, :smm, algo.optimizer, algo.max_iter)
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
    catch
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
    return HistoricalDecomposition{Float64}(
        contribs, init_cond, Matrix{Float64}(data_eff'),
        Matrix{Float64}(sm.smoothed_shocks'), T_obs,
        string.(prob.observation.obs_names), shk_names, :kalman_smoother;
        dates=(prob.dates === nothing ? nothing : string.(prob.dates)))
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
    Lq = all(iszero, ss_ref.Q) ? zeros(T, n_shk, n_shk) :
         Matrix{T}(safe_cholesky(0.5 * (ss_ref.Q + ss_ref.Q'); silent=true))
    Lh = all(iszero, ss_ref.H) ? zeros(T, n_obs, n_obs) :
         Matrix{T}(safe_cholesky(0.5 * (ss_ref.H + ss_ref.H'); silent=true))

    for (s, di) in enumerate(idx)
        ss_s = ss_ref
        if haskey(result.solver_kwargs, :estimation_problem)
            try
                _, _, comp = _solve_problem_at_theta(result.solver_kwargs.estimation_problem,
                                                     vec(result.theta_draws[di, :]))
                comp.state_space !== nothing && (ss_s = comp.state_space)
            catch
            end
        end
        x = zeros(T, size(ss_s.G1, 1))
        for t in 1:T_sim
            eps_t = Lq * randn(rng, T, size(ss_s.impact, 2))
            me_t = Lh * randn(rng, T, n_obs)
            x = ss_s.G1 * x + ss_s.impact * eps_t
            y_t = ss_s.Z * x .+ ss_s.d .+ me_t
            paths[s, t, :] = y_t
        end
        if result.trends !== nothing && result.spec isa _CompiledSpec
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
        return 1.0 / max(info.precision, 1e-12)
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
        return 1.0 / max(info.precision, 1e-12)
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
        s = m.settings
        meth = Symbol(get(s, "method", String(result.method)))
        if meth === :smc
            return estimate(prob, SMC(; n_smc=Int(get(s, "n_smc", 500))); seed=m.seed)
        else
            return estimate(prob, RWMH(; n_draws=Int(get(s, "n_draws", size(result.theta_draws, 1))),
                                       burnin=Int(get(s, "burnin", 0))); seed=m.seed)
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

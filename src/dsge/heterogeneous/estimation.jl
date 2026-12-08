# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Bayesian estimation dispatch for Heterogeneous Agent DSGE models.

Provides:
- `estimate_dsge_bayes(::ModelSpec, ...)` — Bayesian estimation via Random-Walk MH
- `_build_ha_likelihood_fn` — HA-specific likelihood closure (Kalman on reduced system)
- `_update_ha_params` — update parameters across aggregate and heterogeneous blocks
- `_build_ha_observation_equation` — map observables to the reduced state space

The key insight: `HADSGESolution` contains a `DSGESolution` (the linearized reduced
system from SSJ or Reiter), so we reuse the Kalman filter infrastructure directly.

# References
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375-2408.
- Herbst, E. & Schorfheide, F. (2014). Sequential Monte Carlo Sampling for DSGE Models.
  *Journal of Applied Econometrics*, 29(7), 1073-1098.
"""

using LinearAlgebra
using Random
using Statistics
using Distributions

# =============================================================================
# _update_ha_params — update parameters across aggregate and HA blocks
# =============================================================================

"""
    _update_ha_params(spec, param_names, theta) → ModelSpec{T}

Create a new `ModelSpec` with updated parameter values. Parameters may live in:
- `spec.param_values` (aggregate model params like alpha, rho_z)
- `_hh(spec).het_params` (HA-specific params)
- `_hh(spec).individual.beta` (discount factor, matched by `:beta` or `:beta_hh`)
"""
function _update_ha_params(spec::ModelSpec{T}, param_names::Vector{Symbol},
                            theta::Vector{T}) where {T<:AbstractFloat}
    # Copy mutable containers
    new_agg_pv = copy(spec.param_values)
    new_het_pv = copy(_hh(spec).het_params)
    new_beta = _hh(spec).individual.beta

    for (i, pn) in enumerate(param_names)
        if pn === :beta || pn === :beta_hh
            new_beta = theta[i]
        elseif haskey(new_agg_pv, pn)
            new_agg_pv[pn] = theta[i]
        else
            new_het_pv[pn] = theta[i]
        end
    end

    ip = _hh(spec).individual
    new_ip = IndividualProblem{T}(
        ip.utility, ip.utility_prime, ip.utility_prime_inv,
        new_beta, ip.budget_fn, ip.borrowing_constraint,
        ip.adjustment_cost, ip.n_asset_dims; labor=ip.labor
    )
    spec2 = _replace_household(spec; individual=new_ip, het_params=new_het_pv)
    return _respec(spec2, new_agg_pv)
end

# =============================================================================
# _build_ha_observation_equation — map observables to the reduced state space
# =============================================================================

"""
    _build_ha_observation_equation(sol, observables, measurement_error) → (Z, d, H)

Build the observation equation matrices (Z, d, H) mapping the reduced linear
state space to observables.

The challenge: the `linear_solution` inside `HADSGESolution` has synthetic
variable names (x_1, x_2, ...) from the Ho-Kalman realization. Observables
refer to aggregate variables (K, Y, r, w, etc.).

Strategy:
1. Try to match observables to the linear solution's `spec.endog` by name.
2. If no name match, use the last `n_obs` states in the reduced system
   (in SSJ, the reduced states capture the dominant modes of aggregate dynamics).

Observation equation: `y_t = Z * x_t + d + v_t`, `v_t ~ N(0, H)`.
"""
function _build_ha_observation_equation(sol::HADSGESolution{T},
                                         observables::Vector{Symbol},
                                         measurement_error) where {T<:AbstractFloat}
    linear = sol.linear_solution
    n_states = size(linear.G1, 1)
    n_obs = length(observables)
    n_obs == 0 && throw(ArgumentError("observables must be non-empty"))

    # Build Z from the Ho-Kalman/Reiter observation map C_obs (#227/#228): the
    # reduced SSJ/Reiter system is expressed in synthetic coordinates x_1..x_n, so
    # matching observables against `linear.spec.endog` always failed for real
    # aggregates and the old code fell back to an arbitrary reduced-state index with
    # a unit loading — Z and d referenced incompatible coordinates and the
    # likelihood was meaningless. Instead, select the C_obs row whose aggregate name
    # matches each requested observable; if none matches, error loudly (this
    # ArgumentError correctly rethrows out of the likelihood rather than degrading
    # to -Inf) instead of silently assigning a wrong loading.
    C_obs = sol.C_obs
    agg_names = _ha_obs_names(sol)                 # one name per row of C_obs
    size(C_obs, 2) == n_states || throw(DimensionMismatch(
        "HA observation equation: C_obs has $(size(C_obs, 2)) columns, expected $n_states reduced states — align observation map with reduced state dimension."))
    size(C_obs, 1) == length(agg_names) || throw(DimensionMismatch(
        "HA observation equation: C_obs has $(size(C_obs, 1)) rows, expected $(length(agg_names)) aggregate outputs — align C_obs with aggregate output names."))

    Z = zeros(T, n_obs, n_states)
    for (i, obs) in enumerate(observables)
        row = findfirst(==(string(obs)), agg_names)
        if row === nothing
            throw(ArgumentError(
                "estimate_dsge_bayes (HA): observable :$obs has no match in the reduced system's aggregate outputs $(agg_names) — choose observables exposed by the reduced HA (SSJ/Reiter) system."))
        end
        Z[i, :] .= @view C_obs[row, :]
    end

    # d: steady-state values of observables
    d = zeros(T, n_obs)
    for (i, obs) in enumerate(observables)
        if haskey(sol.steady_state.aggregates, obs)
            d[i] = sol.steady_state.aggregates[obs]
        elseif haskey(sol.steady_state.prices, obs)
            d[i] = sol.steady_state.prices[obs]
        end
    end

    # H: measurement error covariance. Default is ZERO; a nonzero default would mask
    # stochastic singularity (the reduced HA system has size(linear.impact,2) aggregate
    # shocks — architecturally 1 for SSJ/Reiter).
    if measurement_error === nothing
        H = zeros(T, n_obs, n_obs)
        n_shocks = size(linear.impact, 2)
        if n_obs > n_shocks
            throw(StochasticSingularityError(
                "$n_obs observables exceed $n_shocks aggregate structural shock(s) in the " *
                "reduced HA system; the model-implied observation covariance is singular and " *
                "the likelihood is ill-defined. Add measurement error (measurement_error=:auto " *
                "or a vector of SDs) or reduce the number of observables."))
        end
    else
        me = Vector{T}(measurement_error)
        length(me) == n_obs || throw(ArgumentError(
            "measurement_error length ($(length(me))) must match observables ($n_obs)"))
        H = diagm(me .^ 2)
    end

    return Z, d, H
end

# =============================================================================
# _build_ha_likelihood_fn — HA-specific likelihood closure
# =============================================================================

"""
    _build_ha_likelihood_fn(spec, param_names, data, observables,
                             measurement_error, ha_method, ha_kwargs) → Function

Build a closure `θ → log p(Y|θ)` for Bayesian HA-DSGE estimation.

For each parameter vector:
1. Update the `ModelSpec` parameters via `_update_ha_params`.
2. Solve the HA model (steady state + linearize via SSJ/Reiter).
3. Extract the reduced linear system from `HADSGESolution.linear_solution`.
4. Build the observation equation mapping observables to the reduced states.
5. Evaluate the Kalman log-likelihood on the reduced linear state space.

Returns `-Inf` on any failure (non-convergence, singular matrices, etc.).
"""
function _build_ha_likelihood_fn(spec::ModelSpec{T}, param_names::Vector{Symbol},
                                  data::AbstractMatrix, observables::Vector{Symbol},
                                  measurement_error, ha_method::Symbol,
                                  ha_kwargs::NamedTuple;
                                  failures::Threads.Atomic{Int}=Threads.Atomic{Int}(0),
                                  evals::Threads.Atomic{Int}=Threads.Atomic{Int}(0)) where {T<:AbstractFloat}
    data_mat = Matrix{T}(data)

    function ll_fn(theta::Vector{T})
        Threads.atomic_add!(evals, 1)
        try
            # Update parameters in both aggregate_spec and het_params
            new_spec = _update_ha_params(spec, param_names, theta)

            # Solve the HA model (steady state + linearize)
            sol = solve(new_spec; method=ha_method, ha_kwargs...)

            # Validate solution
            if !(sol isa HADSGESolution)
                Threads.atomic_add!(failures, 1)
                return T(-Inf)
            end
            if !is_determined(sol)
                Threads.atomic_add!(failures, 1)
                return T(-Inf)
            end

            # Extract the reduced linear system
            linear_sol = sol.linear_solution
            if linear_sol === nothing
                Threads.atomic_add!(failures, 1)
                return T(-Inf)
            end

            # Build observation equation from the reduced state space
            Z, d, H = _build_ha_observation_equation(sol, observables, measurement_error)
            ss = _build_state_space(linear_sol, Z, d, H)

            # Evaluate Kalman log-likelihood
            ll = _kalman_loglikelihood(ss, data_mat)
            if isfinite(ll)
                return ll
            else
                Threads.atomic_add!(failures, 1)
                return T(-Inf)
            end
        catch e
            if _benign_solve_error(e)
                Threads.atomic_add!(failures, 1)
                return T(-Inf)
            end
            rethrow(e)
        end
    end

    return ll_fn
end

"""
    _build_ha_result_solution(spec, param_names, post_draws, post_log_posterior,
                              observables, measurement_error, ha_method, ha_kwargs)
        -> (linear_sol, ss_result, solved_at, theta_used)

Build the HA result-container solution at the posterior mean; if that fails to produce a
valid (finite) reduced solution, fall back to the **highest-posterior draw** — marked as
such (`solved_at`), never the old silent substitution of the ORIGINAL pre-estimation spec
(E-25 / #149). The validity gate (`isfinite` on the reduced `G1`/`impact`) is intentionally
looser than the likelihood's determinacy gate so a previously-accepted posterior-mean
solution is not newly demoted to the fallback; it also rejects a NaN-filled solution
returned without throwing. Errors loudly if neither candidate solves. Aligns the
`solved_at` convention with the aggregate fallback ([T044]/#143).
"""
function _build_ha_result_solution(spec::ModelSpec{T}, param_names::Vector{Symbol},
        post_draws::AbstractMatrix{<:Real}, post_log_posterior::AbstractVector{<:Real},
        observables::Vector{Symbol}, measurement_error, ha_method::Symbol,
        ha_kwargs::NamedTuple) where {T<:AbstractFloat}
    theta_mean = Vector{T}(vec(mean(post_draws; dims=1)))
    best_idx = argmax(post_log_posterior)
    theta_hpd = Vector{T}(post_draws[best_idx, :])
    candidates = ((theta_mean, :posterior_mean), (theta_hpd, :highest_posterior_draw))
    for (theta_c, tag) in candidates
        # A bad-θ (e.g. NaN-mean) solve may THROW or return a NaN-filled solution; both are
        # rejected. The final ConvergenceError below guarantees no silent wrong result.
        sol_c = try
            solve(_update_ha_params(spec, param_names, theta_c); method=ha_method, ha_kwargs...)
        catch
            nothing
        end
        if sol_c isa HADSGESolution &&
           all(isfinite, sol_c.linear_solution.G1) &&
           all(isfinite, sol_c.linear_solution.impact)
            if tag === :highest_posterior_draw
                @warn "HA Bayesian estimation: posterior-mean solve failed; result container " *
                      "built at the highest-posterior draw (θ index $best_idx). IRFs/FEVD " *
                      "reflect that draw, not the posterior mean — see result.solved_at."
            end
            linear_sol = sol_c.linear_solution
            Z, d, H = _build_ha_observation_equation(sol_c, observables, measurement_error)
            ss_result = _build_state_space(linear_sol, Z, d, H)
            return linear_sol, ss_result, tag, theta_c
        end
    end
    throw(ConvergenceError(
        "estimate_dsge_bayes (HA): neither the posterior mean nor the highest-posterior draw produced a valid (finite) reduced solution under method=:$ha_method — check prior support, model determinacy, or use :ssj / :reiter.";
        iters=length(post_log_posterior)))
end

# =============================================================================
# HA Sequential Monte Carlo (Herbst & Schorfheide 2014) — #649
# =============================================================================
# Tempering loop is `_smc_from_likelihood` in dsge/smc.jl (shared with RA).

function _ha_smc_to_bayesian_dsge(state::SMCState{T}, spec::ModelSpec{T},
        param_names::Vector{Symbol}, prior::DSGEPrior{T},
        post_draws::AbstractMatrix{T}, post_log_posterior::AbstractVector{T},
        observables::Vector{Symbol}, measurement_error,
        ha_method::Symbol, ha_kwargs::NamedTuple,
        n_failed::Int, n_evals::Int,
        data::AbstractMatrix{T}; manifest=nothing) where {T<:AbstractFloat}
    acceptance_rate = isempty(state.acceptance_rates) ? zero(T) : last(state.acceptance_rates)
    linear_sol, ss_result, solved_at, _theta_used = _build_ha_result_solution(
        spec, param_names, post_draws, post_log_posterior,
        observables, measurement_error, ha_method, ha_kwargs)
    return BayesianDSGE{T}(
        post_draws, post_log_posterior, param_names, prior,
        state.log_marginal_likelihood, :smc, acceptance_rate,
        state.ess_history, state.phi_schedule,
        linear_sol.spec, linear_sol, ss_result,
        n_failed, n_evals, solved_at,
        data, observables, measurement_error, ha_method, ha_kwargs;
        manifest=manifest
    )
end

# =============================================================================
# _ha_estimate_dsge_bayes — internal HA dispatch for estimate_dsge_bayes
# =============================================================================

# Default sequence-space (SSJ) truncation length for HA Bayesian estimation. Auclert,
# Bardóczy, Rognlie & Straub (2021) use 300; too-small values truncate persistent HA
# Jacobians and bias the Kalman likelihood (E-24 / #148).
const _HA_DEFAULT_T_HORIZON = 300

"""
    _ha_mh_single_chain(ll_fn, prior, theta0_sorted, n_draws, burnin,
                        proposal_scale, adapt_interval, chain_rng, perturb_init)

Run one adaptive RWMH chain for HA Bayesian estimation. When `perturb_init` is
true (chains 2..C in multi-chain mode), perturbs the initial point within the
prior bounds before sampling.
"""
function _ha_mh_single_chain(ll_fn, prior::DSGEPrior{T}, theta0_sorted::Vector{T},
                             n_draws::Int, burnin::Int, proposal_scale::Float64,
                             adapt_interval::Int, chain_rng::AbstractRNG,
                             perturb_init::Bool) where {T<:AbstractFloat}
    n_params = length(theta0_sorted)
    theta_current = copy(theta0_sorted)

    if perturb_init
        # Dispersed in-bounds starting point for multi-chain convergence diagnostics
        perturbed = false
        for _ in 1:50
            theta_try = theta0_sorted + T(max(proposal_scale, 0.01)) * randn(chain_rng, T, n_params)
            for i in 1:n_params
                lo, hi = prior.lower[i], prior.upper[i]
                span = isfinite(lo) && isfinite(hi) ? hi - lo : one(T)
                margin = T(1e-8) * span
                if isfinite(lo) && theta_try[i] <= lo
                    theta_try[i] = lo + margin
                end
                if isfinite(hi) && theta_try[i] >= hi
                    theta_try[i] = hi - margin
                end
            end
            lp_try = _log_prior(theta_try, prior)
            if isfinite(lp_try)
                ll_try = ll_fn(theta_try)
                if isfinite(ll_try)
                    theta_current = theta_try
                    perturbed = true
                    break
                end
            end
        end
        if !perturbed
            theta_current = copy(theta0_sorted)
        end
    end

    ll_current = ll_fn(theta_current)
    lp_current = _log_prior(theta_current, prior)

    # If initial point has -Inf likelihood, try perturbing
    if !isfinite(ll_current) || !isfinite(lp_current)
        for _ in 1:50
            theta_try = theta_current + T(0.01) * randn(chain_rng, T, n_params)
            for i in 1:n_params
                theta_try[i] = clamp(theta_try[i], prior.lower[i], prior.upper[i])
            end
            ll_try = ll_fn(theta_try)
            lp_try = _log_prior(theta_try, prior)
            if isfinite(ll_try) && isfinite(lp_try)
                theta_current = theta_try
                ll_current = ll_try
                lp_current = lp_try
                break
            end
        end
    end

    # Storage
    draws = zeros(T, n_draws, n_params)
    log_posterior = zeros(T, n_draws)

    # Proposal covariance: scale * I, adapted during sampling
    c2 = T(2.38)^2 / T(n_params)
    proposal_cov = T(proposal_scale)^2 * Matrix{T}(I, n_params, n_params)
    scale_factor = one(T)
    proposal_L = cholesky(Hermitian(proposal_cov)).L

    total_accepted = 0
    window_accepted = 0

    for draw in 1:n_draws
        # Propose
        z = randn(chain_rng, T, n_params)
        theta_star = theta_current + scale_factor * proposal_L * z

        # Evaluate prior
        lp_star = _log_prior(theta_star, prior)

        if isfinite(lp_star)
            # Evaluate likelihood (expensive: full HA solve)
            ll_star = ll_fn(theta_star)

            if isfinite(ll_star)
                # MH acceptance ratio
                log_alpha = (ll_star + lp_star) - (ll_current + lp_current)

                if log(rand(chain_rng, T)) < log_alpha
                    theta_current = theta_star
                    ll_current = ll_star
                    lp_current = lp_star
                    total_accepted += 1
                    window_accepted += 1
                end
            end
        end

        # Store
        draws[draw, :] = theta_current
        log_posterior[draw] = ll_current + lp_current

        # Adapt proposal covariance and scale — ONLY during burn-in (frozen after), so the
        # burn-in-discarded retained chain targets the exact posterior (Roberts & Rosenthal 2007).
        if draw <= burnin && draw % adapt_interval == 0
            # Trailing-window acceptance signal (not the stale cumulative rate).
            window_acc = T(window_accepted) / T(adapt_interval)
            window_accepted = 0

            if draw >= 2 * adapt_interval
                recent_start = max(1, draw - 5 * adapt_interval)
                recent_draws = draws[recent_start:draw, :]

                if size(recent_draws, 1) > n_params + 1
                    sample_cov = cov(recent_draws)
                    sample_cov = (sample_cov + sample_cov') / 2
                    for i in 1:n_params
                        if sample_cov[i, i] < T(1e-10)
                            sample_cov[i, i] = T(1e-10)
                        end
                    end

                    proposal_cov = c2 * sample_cov
                    proposal_L = try
                        cholesky(Hermitian(proposal_cov)).L
                    catch
                        proposal_cov += T(1e-6) * I
                        cholesky(Hermitian(proposal_cov)).L
                    end
                end

                # Adapt scale factor targeting ~23.4% acceptance (trailing window)
                if window_acc > T(0.30)
                    scale_factor *= T(1.1)
                elseif window_acc < T(0.15)
                    scale_factor *= T(0.9)
                end
            end
        end
    end

    acceptance_rate = T(total_accepted) / T(n_draws)
    post_draws = draws[burnin+1:end, :]
    post_log_posterior = log_posterior[burnin+1:end]
    return post_draws, post_log_posterior, acceptance_rate
end

"""
    _ha_estimate_dsge_bayes(spec, data, θ0; priors, kwargs...) → BayesianDSGE{T}

Internal HA dispatch for [`estimate_dsge_bayes`](@ref). Re-solves the HA
steady state and linearizes at each draw; Kalman filter on the reduced system.
Public HA keywords (`ha_method`, `ha_kwargs`, `proposal_scale`, `adapt_interval`)
and measurement-error semantics are documented on the public entry.
"""
function _ha_estimate_dsge_bayes(spec::ModelSpec{T}, data::AbstractMatrix,
                              theta0::Union{AbstractVector{<:Real},
                                            AbstractDict{Symbol,<:Real},NamedTuple};
                              priors::Dict{Symbol,<:Distribution},
                              method::Symbol=:mh,
                              observables::Vector{Symbol}=Symbol[],
                              n_draws::Int=5000,
                              burnin::Int=1000,
                              n_chains::Int=1,
                              n_smc::Int=500,
                              n_mh_steps::Int=1,
                              n_blocks::Int=1,
                              ess_target::Float64=0.5,
                              max_stages::Int=500, min_dphi::Real=1e-10,
                              measurement_error::Union{Nothing,Symbol,Vector{<:Real}}=nothing,
                              ha_method::Symbol=:ssj,
                              ha_kwargs::NamedTuple=(T_horizon=_HA_DEFAULT_T_HORIZON, n_reduced=15),
                              proposal_scale::Float64=0.01,
                              adapt_interval::Int=100,
                              seed::Union{Nothing,Integer}=nothing,
                              rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    if method ∉ (:mh, :smc)
        throw(ArgumentError(
            "HA Bayesian estimation supports only method=:mh (RWMH) and method=:smc; " *
            "got :$method. SMC², HA GMM/SMM, and CT Bayes are out of scope (#649)."))
    end
    n_chains >= 1 || throw(ArgumentError("n_chains must be >= 1, got $n_chains"))
    n_blocks >= 1 || throw(ArgumentError("n_blocks must be >= 1, got $n_blocks"))
    if n_chains > 1 && method !== :mh
        throw(ArgumentError(
            "n_chains > 1 is only supported for method=:mh; got method=:$method"))
    end
    if n_blocks > 1 && method !== :smc
        throw(ArgumentError(
            "n_blocks > 1 is only supported for method=:smc; got method=:$method"))
    end

    # ── 1. Build DSGEPrior from priors dict ──────────────────────────────
    lower_dict = Dict{Symbol,Float64}()
    upper_dict = Dict{Symbol,Float64}()
    for (pn, d) in priors
        lo, hi = _infer_prior_bounds(d)
        lower_dict[pn] = lo
        upper_dict[pn] = hi
    end
    prior = DSGEPrior(priors; lower=lower_dict, upper=upper_dict)
    param_names = prior.param_names  # sorted deterministically

    # ── 2. Handle observables ────────────────────────────────────────────
    if isempty(observables)
        # Default: use first few aggregate endogenous variables
        observables = spec.endog[1:min(3, length(spec.endog))]
    end
    n_obs = length(observables)

    # ── 3. Data handling: resolve orientation by matching n_obs (E-18 / #142) ─
    # Public convention is T×n; the Kalman filter on the reduced system expects
    # n_obs × T_obs internally.
    data_mat = _orient_data(data, n_obs, T)

    # Resolve :auto measurement error against data variance (per-observable). (#141/T042)
    # The stochastic-singularity error itself is raised by _build_ha_observation_equation
    # and rethrown from ll_fn's narrow catch on the first evaluation (HA has no cheap
    # pre-solve shock count).
    measurement_error = _resolve_measurement_error(measurement_error, data_mat, observables)

    # ── 4. Resolve theta0 against sorted prior keys ──────────────────────
    # Dict/NamedTuple resolved by name (order-independent); a positional vector must be
    # in sorted prior-key order and is length-validated (E-12 / H-12 / #136). (The old
    # comment claimed a reordering that never happened — it only cast T.(theta0).)
    theta0_sorted = _resolve_theta0(theta0, param_names, T)
    manifest = _dsge_bayes_manifest(; seed=seed, method=method,
        n_particles=0, n_draws=n_draws, n_smc=n_smc, n_mh_steps=n_mh_steps,
        burnin=burnin, ess_target=ess_target, solver=ha_method,
        solver_kwargs=ha_kwargs, theta0=theta0_sorted,
        extra=Dict{String,Any}("ha_method" => String(ha_method),
                               "ha_kwargs" => _plain_nt_settings(ha_kwargs),
                               "n_chains" => n_chains))

    # ── 5. Build HA likelihood function (tracking failed/total likelihood evals) ──
    lik_failures = Threads.Atomic{Int}(0)
    lik_evals = Threads.Atomic{Int}(0)
    ll_fn = _build_ha_likelihood_fn(spec, param_names, data_mat, observables,
                                     measurement_error, ha_method, ha_kwargs;
                                     failures=lik_failures, evals=lik_evals)

    if method === :smc
        state = _smc_from_likelihood(ll_fn, param_names, prior, theta0_sorted;
                                     n_smc=n_smc, n_mh_steps=n_mh_steps,
                                     ess_target=ess_target, n_blocks=n_blocks,
                                     max_stages=max_stages,
                                     min_dphi=min_dphi, rng=rng)
        state.n_lik_failures = lik_failures[]
        state.n_lik_evals = lik_evals[]
        theta_draws = Matrix{T}(state.theta_particles')
        log_posterior = state.log_likelihoods .+ state.log_priors
        return _ha_smc_to_bayesian_dsge(state, spec, param_names, prior,
                                        theta_draws, log_posterior,
                                        observables, measurement_error,
                                        ha_method, ha_kwargs,
                                        lik_failures[], lik_evals[],
                                        data_mat; manifest=manifest)
    end

    # ── 6. Random-Walk Metropolis-Hastings (single or parallel multi-chain) ──
    local post_draws, post_log_posterior, acceptance_rate
    if n_chains == 1
        post_draws, post_log_posterior, acceptance_rate = _ha_mh_single_chain(
            ll_fn, prior, theta0_sorted, n_draws, burnin,
            proposal_scale, adapt_interval, rng, false)
    else
        chain_seeds = rand(rng, UInt64, n_chains)
        chain_draws = Vector{Matrix{T}}(undef, n_chains)
        chain_lp = Vector{Vector{T}}(undef, n_chains)
        chain_acc = Vector{T}(undef, n_chains)
        _with_single_blas_thread() do
            if Threads.nthreads() > 1
                Threads.@threads :dynamic for c in 1:n_chains
                    local_rng = Xoshiro(chain_seeds[c])
                    d_c, lp_c, acc_c = _ha_mh_single_chain(
                        ll_fn, prior, theta0_sorted, n_draws, burnin,
                        proposal_scale, adapt_interval, local_rng, c > 1)
                    chain_draws[c] = d_c
                    chain_lp[c] = lp_c
                    chain_acc[c] = acc_c
                end
            else
                for c in 1:n_chains
                    local_rng = Xoshiro(chain_seeds[c])
                    d_c, lp_c, acc_c = _ha_mh_single_chain(
                        ll_fn, prior, theta0_sorted, n_draws, burnin,
                        proposal_scale, adapt_interval, local_rng, c > 1)
                    chain_draws[c] = d_c
                    chain_lp[c] = lp_c
                    chain_acc[c] = acc_c
                end
            end
        end
        post_draws = reduce(vcat, chain_draws)
        post_log_posterior = reduce(vcat, chain_lp)
        acceptance_rate = mean(chain_acc)
    end

    # ── 7. Build solution at posterior mean (else the highest-posterior draw, marked) ──
    # No longer silently re-solves the ORIGINAL spec on failure (the E-25/#149 bug); the
    # helper marks which θ the stored solution was built at and errors loudly if none solve.
    linear_sol, ss_result, solved_at, _theta_used = _build_ha_result_solution(
        spec, param_names, post_draws, post_log_posterior,
        observables, measurement_error, ha_method, ha_kwargs)

    # Log marginal likelihood via Geweke (1999) modified harmonic mean (E-04 / #130).
    # `post_log_posterior` stores the per-draw kernel log L(θ) + log π(θ); the MHM is on
    # the same additive scale as the SMC estimator. Returns NaN + @warn on a chain too
    # short to build the truncated-normal weighting density.
    log_ml = _geweke_mhm(post_draws, post_log_posterior)

    res_obj = BayesianDSGE{T}(
        post_draws, post_log_posterior, param_names, prior,
        log_ml, :rwmh, acceptance_rate,
        T[], T[],  # no ESS history or phi schedule for MH
        linear_sol.spec, linear_sol, ss_result,
        lik_failures[], lik_evals[], solved_at,
        data_mat, observables, measurement_error, ha_method, ha_kwargs;
        n_chains=n_chains, manifest=manifest
    )
    _check_mcmc_health(post_draws, "estimate_dsge_bayes"; n_chains=n_chains)
    return res_obj
end

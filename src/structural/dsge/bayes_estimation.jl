# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Public API for Bayesian DSGE estimation and posterior analysis functions.

Provides:
- `estimate_dsge_bayes` — main estimation entry point (SMC, SMC², RWMH)
- `estimate_mode` — posterior mode + Laplace marginal likelihood + RWMH proposal seed
- `posterior_summary` — posterior mean, median, std, credible intervals
- `marginal_likelihood` — log marginal likelihood (`method=:stored` or `:bridge`)
- `bayes_factor` — log Bayes factor between two models
- `prior_posterior_table` — prior vs posterior comparison
- `posterior_predictive` — simulate from posterior draws

References:
- Herbst, E. & Schorfheide, F. (2014). Sequential Monte Carlo Sampling for DSGE Models.
  Journal of Applied Econometrics, 29(7), 1073-1098.
- An, S. & Schorfheide, F. (2007). Bayesian Analysis of DSGE Models.
  Econometric Reviews, 26(2-4), 113-172.
"""


# =============================================================================
# Helper: infer bounds from prior distribution support
# =============================================================================

"""
    _infer_prior_bounds(d::Distribution) → (lower::Float64, upper::Float64)

Infer parameter bounds from the support of a prior distribution.
- Beta: [0, 1]
- InverseGamma, Gamma: [0, +Inf]
- Other bounded: use minimum/maximum if finite
- Default: [-Inf, +Inf]
"""
function _infer_prior_bounds(d::Distribution)
    if d isa Beta
        return (0.0, 1.0)
    elseif d isa InverseGamma || d isa Gamma
        return (0.0, Inf)
    else
        lo = try
            m = minimum(d)
            isfinite(m) ? Float64(m) : -Inf
        catch
            -Inf
        end
        hi = try
            m = maximum(d)
            isfinite(m) ? Float64(m) : Inf
        catch
            Inf
        end
        return (lo, hi)
    end
end

"""
    _build_bayes_prior(priors::Dict{Symbol,<:Distribution}) → DSGEPrior

Build a `DSGEPrior` from a priors dict, auto-inferring parameter bounds from
each distribution's support via `_infer_prior_bounds`.
"""
function _build_bayes_prior(priors::Dict{Symbol,<:Distribution})
    lower_dict = Dict{Symbol,Float64}()
    upper_dict = Dict{Symbol,Float64}()
    for (pn, d) in priors
        lo, hi = _infer_prior_bounds(d)
        lower_dict[pn] = lo
        upper_dict[pn] = hi
    end
    return DSGEPrior(priors; lower=lower_dict, upper=upper_dict)
end

# =============================================================================
# Helper: resolve theta0 (positional / Dict / NamedTuple) onto sorted params
# =============================================================================

"""
    _resolve_theta0(theta0, param_names, ::Type{T}) -> Vector{T}

Resolve the initial parameter vector against the (alphabetically sorted) prior
parameter names (E-12 / H-12 / #136).

- `Dict{Symbol}` / `NamedTuple`: build the internal vector by looking up each name
  in `param_names`, so the input is **order-independent**. Errors if any prior
  parameter is missing from `theta0`, or if `theta0` names a parameter not in the
  priors.
- `AbstractVector`: used positionally and **must be in sorted prior-key order**;
  its length must equal `length(param_names)`, else an `ArgumentError` naming the
  expected parameters is thrown (previously a wrong length failed opaquely much
  later, and a mis-ordered vector was silently permuted onto the wrong parameters).
"""
function _resolve_theta0(theta0, param_names::Vector{Symbol}, ::Type{T}) where {T}
    if theta0 isa AbstractDict || theta0 isa NamedTuple
        for k in keys(theta0)
            k in param_names || throw(ArgumentError(
                "theta0 names unknown parameter :$k; the estimated parameters " *
                "(sorted) are $(param_names)."))
        end
        out = Vector{T}(undef, length(param_names))
        for (i, pn) in enumerate(param_names)
            haskey(theta0, pn) || throw(ArgumentError(
                "theta0 is missing parameter :$pn; provide all of $(param_names)."))
            out[i] = T(theta0[pn])
        end
        return out
    else
        v = collect(theta0)
        length(v) == length(param_names) || throw(ArgumentError(
            "theta0 has length $(length(v)) but the model has $(length(param_names)) " *
            "estimated parameters. Pass a positional vector in sorted prior-key order " *
            "$(param_names), or a Dict/NamedTuple (order-independent)."))
        return T.(v)
    end
end

"""
    _orient_data(data, n_obs, ::Type{T}) -> Matrix{T}

Resolve data orientation by matching a dimension to `n_obs` (the number of
observables), NOT by comparing the two dimensions (E-18 / #142). The public
convention is `T×n` (time in rows, variables in columns); the Kalman/PF routines
expect `n_obs × T_obs` internally, so:

- `size(data, 2) == n_obs`  → `T×n`, transpose to `n_obs × T_obs`;
- `size(data, 1) == n_obs`  → already `n_obs × T_obs`, use as-is;
- otherwise                 → `ArgumentError` naming `n_obs` and the received shape.

The only genuinely ambiguous case is `T == n_obs` (both dimensions equal `n_obs`);
it is resolved as `T×n` (rows = time), consistent with the package convention.
"""
function _orient_data(data::AbstractMatrix, n_obs::Int, ::Type{T}) where {T}
    dm = Matrix{T}(data)
    nrows, ncols = size(dm)
    if ncols == n_obs
        return Matrix{T}(dm')          # T×n (convention) → n_obs × T_obs
    elseif nrows == n_obs
        return dm                       # already n_obs × T_obs
    else
        throw(ArgumentError(
            "data has shape $(size(data)) but neither dimension equals the number of " *
            "observables n_obs=$n_obs. Pass data as T×n (time in rows, variables in columns)."))
    end
end

"""
    _resolve_measurement_error(measurement_error, data_mat, observables) -> Union{Nothing, Vector}

Resolve the `measurement_error` keyword before it reaches the observation-equation
builders. `nothing` passes through (zero ME). `:auto` scales measurement error to
each observable's own variance — √(0.1·var(yᵢ)) per series (DSGE.jl/Dynare heuristic),
which fixes the HA magnitude problem where aggregate observables span different scales
— and emits a warning. A vector passes through as-is. Any other symbol errors.
`data_mat` is n_obs × T_obs.
"""
function _resolve_measurement_error(measurement_error, data_mat::AbstractMatrix{T},
                                     observables::Vector{Symbol}) where {T<:AbstractFloat}
    measurement_error === nothing && return nothing
    if measurement_error isa Symbol
        measurement_error === :auto || throw(ArgumentError(
            "measurement_error Symbol must be :auto, got :$measurement_error"))
        n = size(data_mat, 1)
        me = Vector{T}(undef, n)
        for i in 1:n
            me[i] = sqrt(T(0.1) * var(view(data_mat, i, :)))
        end
        @warn "measurement_error=:auto: added per-observable measurement error at 10% of " *
              "each series' variance" observables sds=me
        return me
    end
    return Vector{T}(measurement_error)
end

"""
    _empty_residual_bayes_msg(spec) -> String

Named `#649` error for families with no residual / Kalman observation equation
(DCEGM MIT, life-cycle shooting, continuous-time HA).
"""
function _empty_residual_bayes_msg(spec::_CompiledSpec)
    families = String[string(typeof(a)) for a in values(spec.agents) if !(a isa HouseholdSystem)]
    fam = isempty(families) ? "empty-residual (n_endog == 0)" : join(unique(families), "/")
    return "estimate_dsge_bayes has no Kalman / particle-filter likelihood for " *
           "$fam models (n_endog=$(spec.n_endog))."
end

function _require_estimable_spec(fn::Symbol, spec::_CompiledSpec)
    for a in values(spec.agents)
        if a isa HouseholdSystem
            fn === :estimate_dsge_bayes || throw(ArgumentError(
                "HA $fn is not supported; use estimate_dsge_bayes for HouseholdSystem specs."))
        else
            throw(ArgumentError(
                "$fn has no estimation support for agent payload $(typeof(a))."))
        end
    end
    if spec.n_endog == 0 && !_spec_has_household(spec)
        if fn === :estimate_dsge_bayes
            throw(ArgumentError(_empty_residual_bayes_msg(spec)))
        end
        throw(ArgumentError(
            "$fn has no residual / state-space likelihood for empty-residual " *
            "(n_endog == 0) models (n_endog=$(spec.n_endog))."))
    end
    return nothing
end

"""Resolve omitted Bayes draw counts: RA (RWMH 10000/5000, NUTS/HMC 1000/500, SMC/SMC2 5000) vs HA (RWMH 5000/1000, SMC 500)."""
function _resolve_bayes_defaults(is_ha::Bool, method::Symbol, n_draws, burnin)
    if method === :smc || method === :smc2
        d = n_draws === nothing ? (is_ha ? 500 : 5000) : Int(n_draws)
        b = burnin === nothing ? 0 : Int(burnin)
    elseif method === :nuts || method === :hmc
        d = n_draws === nothing ? 1000 : Int(n_draws)
        b = burnin === nothing ? 500 : Int(burnin)
    else
        d = n_draws === nothing ? (is_ha ? 5000 : 10000) : Int(n_draws)
        b = burnin === nothing ? (is_ha ? 1000 : 5000) : Int(burnin)
    end
    return (n_draws=d, burnin=b)
end

# Deterministic nonlinear likelihood closure for filter in (:inversion, :qkf, :ckf)
function _build_nonlinear_likelihood_fn(spec::_CompiledSpec{T}, param_names::Vector{Symbol},
                                        data::AbstractMatrix, observables::Vector{Symbol},
                                        measurement_error, solver::Symbol,
                                        solver_kwargs::NamedTuple, filter::Symbol;
                                        trends::Union{Nothing,ObservationTrends{T}}=nothing,
                                        failures::Threads.Atomic{Int}=Threads.Atomic{Int}(0),
                                        evals::Threads.Atomic{Int}=Threads.Atomic{Int}(0)) where {T<:AbstractFloat}
    data_m = Matrix{T}(data)
    eff_solver = solver === :gensys ? :perturbation : solver
    eff_kwargs = if solver === :gensys
        ord_def = filter === :ckf ? 3 : 2
        merge((order=ord_def,), solver_kwargs)
    else
        solver_kwargs
    end
    ss_warm = _SSWarmStart{T}(isempty(spec.steady_state) ? T[] : copy(spec.steady_state))
    can_warm_ss = !spec.linear && spec.ss_fn === nothing

    function nl_ll_fn(theta::Vector{T})
        Threads.atomic_add!(evals, 1)
        try
            new_pv = copy(spec.param_values)
            for (i, pn) in enumerate(param_names)
                new_pv[pn] = theta[i]
            end
            new_spec = _respec(spec, new_pv)
            if can_warm_ss
                guess = @atomic ss_warm.ss
                if !isempty(guess)
                    new_spec = try
                        compute_steady_state(new_spec; initial_guess=guess)
                    catch e_ss
                        _benign_solve_error(e_ss) || rethrow(e_ss)
                        compute_steady_state(new_spec)
                    end
                else
                    new_spec = compute_steady_state(new_spec)
                end
                if !isempty(new_spec.steady_state) && all(isfinite, new_spec.steady_state)
                    @atomic ss_warm.ss = copy(new_spec.steady_state)
                end
            else
                new_spec = compute_steady_state(new_spec)
            end

            sol = _with_silent_determinacy() do
                solve(new_spec; method=eff_solver, eff_kwargs...)
            end
            if !is_determined(sol)
                Threads.atomic_add!(failures, 1)
                return T(-Inf)
            end

            data_t = trends === nothing ? data_m :
                     data_m .- _trend_matrix(trends, new_spec.param_values, size(data_m, 2), T)

            ll = if filter === :inversion
                if sol isa PerturbationSolution || sol isa ProjectionSolution
                    inversion_filter_loglik(sol, data_t, observables)
                else
                    T(-Inf)
                end
            elseif filter === :qkf
                sol isa PerturbationSolution ?
                    quadratic_kalman_loglik(sol, data_t, observables; measurement_error=measurement_error) :
                    T(-Inf)
            elseif filter === :ckf
                sol isa PerturbationSolution ?
                    cubic_kalman_loglik(sol, data_t, observables; measurement_error=measurement_error) :
                    T(-Inf)
            else
                T(-Inf)
            end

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

    return nl_ll_fn
end

function _dsge_bayes_manifest(; seed, method, n_particles, n_draws, n_mh_steps,
                               burnin, ess_target, solver, solver_kwargs, theta0,
                               keep_burnin=false, transform=true, proposal=:adaptive,
                               rng=nothing, data=nothing, spec=nothing,
                               extra=Dict{String,Any}())
    settings = Dict{String,Any}(
        "method"         => String(method),
        "n_particles"    => Int(n_particles),
        "n_draws"        => Int(n_draws),
        "n_mh_steps"     => Int(n_mh_steps),
        "burnin"         => Int(burnin),
        "ess_target"     => Float64(ess_target),
        "solver"         => String(solver),
        "solver_kwargs"  => _plain_nt_settings(solver_kwargs),
        "theta0"         => Vector{Float64}(theta0),
        "keep_burnin"    => keep_burnin,
        "transform"      => transform,
        "proposal"       => String(proposal),
    )
    merge!(settings, extra)
    return capture_manifest(; seed=seed, rng=rng, data=data, spec=spec, settings=settings)
end

# =============================================================================
# Compiler dispatch firewall for estimate_dsge_bayes(::_CompiledSpec)
# =============================================================================
# Decouples HA, SMC (Kalman / deterministic NL / PF), SMC² (deterministic NL / PF),
# gradient samplers (NUTS / HMC + IFT adjoints), and RWMH (adaptive / NL / mode)
# behind a `Dict{Symbol,Function}` firewall so a `:smc` or `:rwmh` caller only
# infers its own sampler backend rather than the entire Bayesian estimation graph.

@noinline function _bayes_dispatch_ha(
    spec::_CompiledSpec, data::AbstractMatrix, theta0,
    priors::Dict{Symbol,<:Distribution}, method, observables::Vector{Symbol},
    n_draws, burnin, n_chains::Int, n_mh_steps::Int, n_blocks::Int,
    ess_target::Float64, measurement_error, prefilter::Symbol,
    observation_trends, keep_burnin::Bool, solver::Symbol,
    solver_kwargs::NamedTuple, likelihood::Symbol, delayed_acceptance,
    filter::Symbol, mutation::Symbol, proposal::Symbol, transform::Bool,
    max_stages::Int, min_dphi::Real, rng::AbstractRNG, seed, kwargs,
)
    (count(a -> a isa HouseholdSystem, values(spec.agents)) == 1 &&
     length(spec.agents) == 1) || throw(ArgumentError(
        "estimate_dsge_bayes: estimation supports exactly one household population; " *
        "this spec has $(length(spec.agents)) agent systems. Multi-population " *
        "estimation is out of scope (#651)."))
    # `method === nothing` is the omitted-keyword case: keep historical HA
    # RWMH. An explicit `method=:smc` requests HA SMC (#649).
    ha_method_est = method === nothing ? :rwmh : method
    defs = _resolve_bayes_defaults(true, ha_method_est, n_draws, burnin)
    prefilter === :none || throw(ArgumentError(
        "estimate_dsge_bayes: `prefilter` is not supported for HA specs " *
        "(HA likelihood is built on the reduced SS; filter the data first)."))
    observation_trends === nothing || throw(ArgumentError(
        "estimate_dsge_bayes: `observation_trends` is not supported for HA specs."))
    keep_burnin && throw(ArgumentError(
        "estimate_dsge_bayes: `keep_burnin` is not supported for HA specs."))
    solver === :gensys || throw(ArgumentError(
        "estimate_dsge_bayes: `solver` is not supported for HA specs."))
    isempty(solver_kwargs) || throw(ArgumentError(
        "estimate_dsge_bayes: `solver_kwargs` is not supported for HA specs."))
    likelihood === :auto || throw(ArgumentError(
        "estimate_dsge_bayes: `likelihood` is not supported for HA specs."))
    delayed_acceptance !== false && throw(ArgumentError(
        "estimate_dsge_bayes: `delayed_acceptance` is not supported for HA specs."))
    filter === :auto || throw(ArgumentError(
        "estimate_dsge_bayes: `filter` is not supported for HA specs."))
    mutation === :rwmh || throw(ArgumentError(
        "estimate_dsge_bayes: `mutation` is not supported for HA specs."))
    proposal in (:adaptive, :mode) || throw(ArgumentError(
        "estimate_dsge_bayes: `proposal` must be :adaptive or :mode for HA specs, got :$proposal."))
    return _ha_estimate_dsge_bayes(spec, data, theta0;
        priors=priors, method=ha_method_est, observables=observables,
        n_draws=defs.n_draws, burnin=defs.burnin, n_chains=n_chains,
        n_mh_steps=n_mh_steps, n_blocks=n_blocks,
        ess_target=ess_target, measurement_error=measurement_error,
        proposal=proposal, transform=transform,
        max_stages=max_stages, min_dphi=min_dphi, rng=rng, seed=seed, kwargs...)
end

@noinline function _bayes_dispatch_smc_kalman(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, trends,
    n_draws::Int, n_mh_steps::Int, ess_target::Float64, n_blocks::Int,
    block_strategy::Symbol, fixed_blocks, mutation::Symbol,
    max_stages::Int, min_dphi::Real,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    state = _smc_sample(spec, data_mat, param_names, prior, theta0_sorted;
                         n_smc=n_draws, n_mh_steps=n_mh_steps,
                         ess_target=ess_target, n_blocks=n_blocks,
                         block_strategy=block_strategy, fixed_blocks=fixed_blocks,
                         mutation=mutation,
                         observables=observables,
                         measurement_error=measurement_error,
                         solver=solver, solver_kwargs=solver_kwargs,
                         trends=trends,
                         max_stages=max_stages, min_dphi=min_dphi, rng=rng)
    return _smc_state_to_bayesian_dsge(state, prior, param_names, spec, :smc,
                                        observables, measurement_error,
                                        solver, solver_kwargs, data_mat,
                                        prefilter_spec, trends_record;
                                        manifest=manifest)
end

@noinline function _bayes_smc_det_nl_impl(
    method_sym::Symbol,
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, filter::Symbol, trends,
    n_draws::Int, n_mh_steps::Int, ess_target::Float64, n_blocks::Int,
    block_strategy::Symbol, fixed_blocks, mutation::Symbol,
    max_stages::Int, min_dphi::Real,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    lik_failures = Threads.Atomic{Int}(0)
    lik_evals = Threads.Atomic{Int}(0)
    ll_nl = _build_nonlinear_likelihood_fn(spec, param_names, data_mat, observables,
                                           measurement_error, solver, solver_kwargs, filter;
                                           trends=trends, failures=lik_failures, evals=lik_evals)
    state = _smc_from_likelihood(ll_nl, param_names, prior, theta0_sorted;
                                 n_smc=n_draws, n_mh_steps=n_mh_steps,
                                 ess_target=ess_target, n_blocks=n_blocks,
                                 block_strategy=block_strategy, fixed_blocks=fixed_blocks,
                                 mutation=mutation,
                                 max_stages=max_stages, min_dphi=min_dphi, rng=rng)
    state.n_lik_failures = lik_failures[]
    state.n_lik_evals = lik_evals[]
    eff_slv = solver === :gensys ? :perturbation : solver
    eff_kw = solver === :gensys ? merge((order=(filter === :ckf ? 3 : 2),), solver_kwargs) : solver_kwargs
    return _smc_state_to_bayesian_dsge(state, prior, param_names, spec, method_sym,
                                        observables, measurement_error,
                                        eff_slv, eff_kw, data_mat,
                                        prefilter_spec, trends_record;
                                        manifest=manifest)
end

@noinline function _bayes_dispatch_smc_det_nl(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, filter::Symbol, trends,
    n_draws::Int, n_mh_steps::Int, ess_target::Float64, n_blocks::Int,
    block_strategy::Symbol, fixed_blocks, mutation::Symbol,
    max_stages::Int, min_dphi::Real,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    return _bayes_smc_det_nl_impl(
        :smc, spec, param_names, prior, theta0_sorted, data_mat, observables,
        measurement_error, solver, solver_kwargs, filter, trends,
        n_draws, n_mh_steps, ess_target, n_blocks, block_strategy,
        fixed_blocks, mutation, max_stages, min_dphi,
        prefilter_spec, trends_record, manifest, rng)
end

@noinline function _bayes_dispatch_smc2_det_nl(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, filter::Symbol, trends,
    n_draws::Int, n_mh_steps::Int, ess_target::Float64, n_blocks::Int,
    block_strategy::Symbol, fixed_blocks, mutation::Symbol,
    max_stages::Int, min_dphi::Real,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    return _bayes_smc_det_nl_impl(
        :smc2, spec, param_names, prior, theta0_sorted, data_mat, observables,
        measurement_error, solver, solver_kwargs, filter, trends,
        n_draws, n_mh_steps, ess_target, n_blocks, block_strategy,
        fixed_blocks, mutation, max_stages, min_dphi,
        prefilter_spec, trends_record, manifest, rng)
end

@noinline function _bayes_dispatch_smc_pf(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, filter::Symbol,
    n_draws::Int, n_particles::Int, n_mh_steps::Int, ess_target::Float64,
    n_blocks::Int, block_strategy::Symbol, fixed_blocks,
    delayed_acceptance, screen_method::Symbol, n_screen,
    max_stages::Int, min_dphi::Real,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    state = _smc2_sample(spec, data_mat, param_names, prior, theta0_sorted;
                          n_smc=n_draws, n_particles=n_particles,
                          n_mh_steps=n_mh_steps, ess_target=ess_target,
                          n_blocks=n_blocks, block_strategy=block_strategy,
                          fixed_blocks=fixed_blocks,
                          observables=observables,
                          measurement_error=measurement_error,
                          solver=solver, solver_kwargs=solver_kwargs,
                          delayed_acceptance=delayed_acceptance,
                          screen_method=screen_method, n_screen=n_screen,
                          filter=filter,
                          max_stages=max_stages, min_dphi=min_dphi, rng=rng)
    return _smc_state_to_bayesian_dsge(state, prior, param_names, spec, :smc2,
                                        observables, measurement_error,
                                        solver, solver_kwargs, data_mat,
                                        prefilter_spec, trends_record;
                                        manifest=manifest)
end

@noinline function _bayes_dispatch_smc2_pf(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, filter::Symbol,
    n_draws::Int, n_particles::Int, n_mh_steps::Int, ess_target::Float64,
    n_blocks::Int, block_strategy::Symbol, fixed_blocks,
    delayed_acceptance, screen_method::Symbol, n_screen,
    max_stages::Int, min_dphi::Real,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    pf_filter = filter === :tpf ? :tpf : :bootstrap
    state = _smc2_sample(spec, data_mat, param_names, prior, theta0_sorted;
                          n_smc=n_draws, n_particles=n_particles,
                          n_mh_steps=n_mh_steps, ess_target=ess_target,
                          n_blocks=n_blocks, block_strategy=block_strategy,
                          fixed_blocks=fixed_blocks,
                          observables=observables,
                          measurement_error=measurement_error,
                          solver=solver, solver_kwargs=solver_kwargs,
                          delayed_acceptance=delayed_acceptance,
                          screen_method=screen_method, n_screen=n_screen,
                          filter=pf_filter,
                          max_stages=max_stages, min_dphi=min_dphi, rng=rng)
    return _smc_state_to_bayesian_dsge(state, prior, param_names, spec, :smc2,
                                        observables, measurement_error,
                                        solver, solver_kwargs, data_mat,
                                        prefilter_spec, trends_record;
                                        manifest=manifest)
end

@noinline function _bayes_dispatch_grad(
    spec::_CompiledSpec{T}, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::Vector{T}, data_mat::Matrix{T}, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple,
    filter::Symbol, is_det_nl_filter::Bool, trends,
    method::Symbol, n_draws::Int, burnin::Int, n_chains::Int, keep_burnin::Bool,
    step_size::Real, n_leapfrog::Int, adapt_delta, max_tree_depth::Int,
    mass_matrix::Symbol, prefilter_spec, trends_record, manifest, rng::AbstractRNG,
) where {T<:AbstractFloat}
    pt = ParameterTransform(prior.lower, prior.upper)
    lik_failures = Threads.Atomic{Int}(0)
    lik_evals = Threads.Atomic{Int}(0)
    ll_base = if is_det_nl_filter
        _build_nonlinear_likelihood_fn(spec, param_names, data_mat, observables,
                                       measurement_error, solver, solver_kwargs, filter;
                                       trends=trends, failures=lik_failures, evals=lik_evals)
    else
        _build_likelihood_fn(spec, param_names, data_mat, observables,
                             measurement_error, solver, solver_kwargs;
                             trends=trends, failures=lik_failures, evals=lik_evals)
    end
    use_adjoint = !is_det_nl_filter && _can_use_compiled_kernel(spec) && !spec.linear &&
                  trends === nothing && solver in (:gensys, :klein, :blanchard_kahn)
    n_p = length(param_names)
    delta_eff = adapt_delta === nothing ? (method === :nuts ? 0.8 : 0.65) : Float64(adapt_delta)
    eff_slv = (is_det_nl_filter && solver === :gensys) ? :perturbation : solver
    eff_kw = (is_det_nl_filter && solver === :gensys) ?
             merge((order=(filter === :ckf ? 3 : 2),), solver_kwargs) : solver_kwargs

    _run_grad_chain = let spec = spec, param_names = param_names, data_m = data_mat,
                          observables = observables, measurement_error = measurement_error,
                          solver = solver, solver_kwargs = solver_kwargs, trends = trends,
                          prior = prior, pt = pt, theta0_s = theta0_sorted,
                          ll_base = ll_base, use_adjoint = use_adjoint, n_p = n_p,
                          lik_evals = lik_evals, lik_failures = lik_failures,
                          meth = method, nd = n_draws, bi = burnin,
                          step_size = step_size, n_leapfrog = n_leapfrog,
                          delta_eff = delta_eff, max_tree_depth = max_tree_depth,
                          mass_matrix = mass_matrix, keep_burnin = keep_burnin
        function _spec_ll_grad(th::Vector{Float64})
            th_T = T.(th)
            if use_adjoint
                try
                    ll_a, g_a = _compiled_spec_adjoint_gradient(
                        spec, param_names, th_T, data_m, observables,
                        measurement_error, solver, solver_kwargs; trends=trends)
                    if isfinite(ll_a) && length(g_a) == n_p && all(isfinite, g_a)
                        Threads.atomic_add!(lik_evals, 1)
                        return Float64(ll_a), Float64.(g_a)
                    elseif ll_a == T(-Inf)
                        Threads.atomic_add!(lik_evals, 1)
                        Threads.atomic_add!(lik_failures, 1)
                        return -Inf, zeros(Float64, n_p)
                    end
                catch e
                    _benign_solve_error(e) || rethrow(e)
                    Threads.atomic_add!(lik_evals, 1)
                    Threads.atomic_add!(lik_failures, 1)
                    return -Inf, zeros(Float64, n_p)
                end
            end
            ll_fd, g_fd = _smc_eval_grad_helper(ll_base, nothing, th_T)
            return Float64(ll_fd), Float64.(g_fd)
        end
        prior_grad_fn(th::Vector{Float64}) = _prior_logpdf_and_grad(prior, th)

        function(c_rng::AbstractRNG, perturb::Bool)
            th_c = Float64.(theta0_s)
            if perturb
                for i in 1:n_p
                    lo, hi = Float64(prior.lower[i]), Float64(prior.upper[i])
                    span = isfinite(lo) && isfinite(hi) ? (hi - lo) : max(abs(th_c[i]), 1.0)
                    margin = 1e-6 * span
                    cand = th_c[i] + 0.02 * span * randn(c_rng)
                    isfinite(lo) && (cand = max(cand, lo + margin))
                    isfinite(hi) && (cand = min(cand, hi - margin))
                    th_c[i] = cand
                end
            end
            d_c, lp_c, acc_c, _ = if meth === :nuts
                _nuts_sample(_spec_ll_grad, prior_grad_fn, pt, th_c;
                             n_draws=nd, burnin=bi, step_size=step_size,
                             adapt_delta=delta_eff, max_tree_depth=max_tree_depth,
                             mass_matrix=mass_matrix, rng=c_rng)
            else
                _hmc_sample(_spec_ll_grad, prior_grad_fn, pt, th_c;
                            n_draws=nd, burnin=bi, step_size=step_size,
                            n_leapfrog=n_leapfrog, adapt_delta=delta_eff,
                            mass_matrix=mass_matrix, rng=c_rng)
            end
            if !keep_burnin && bi > 0
                keep = min(bi, nd - 1)
                d_c = d_c[(keep + 1):end, :]
                lp_c = lp_c[(keep + 1):end]
            end
            return Matrix{T}(d_c), Vector{T}(lp_c), T(acc_c)
        end
    end

    local draws_g::Matrix{T}, lp_g::Vector{T}, acc_g::T
    if n_chains == 1
        draws_g, lp_g, acc_g = _run_grad_chain(rng, false)
    else
        chain_seeds = rand(rng, UInt64, n_chains)
        cd = Vector{Matrix{T}}(undef, n_chains)
        cl = Vector{Vector{T}}(undef, n_chains)
        ca = Vector{T}(undef, n_chains)
        _with_single_blas_thread() do
            _parallel_for(n_chains; max_threads=_default_qz_threads()) do c
                d_c, l_c, a_c = _run_grad_chain(Random.Xoshiro(chain_seeds[c]), c > 1)
                cd[c] = d_c
                cl[c] = l_c
                ca[c] = a_c
            end
        end
        draws_g = reduce(vcat, cd)
        lp_g = reduce(vcat, cl)
        acc_g = mean(ca)
    end

    post_draws_g, post_lp_g = _post_burnin_slice(draws_g, lp_g, n_chains, burnin, keep_burnin)
    theta_mean_g = vec(mean(post_draws_g; dims=1))
    sol_g, ss_g, solved_at_g = _build_solution_mean_or_hpd(
        spec, param_names, theta_mean_g, post_draws_g, post_lp_g,
        observables, measurement_error, eff_slv, eff_kw)
    log_ml_g = _geweke_mhm(post_draws_g, post_lp_g)
    res_obj = BayesianDSGE{T}(
        draws_g, lp_g, param_names, prior,
        log_ml_g, method, acc_g,
        T[], T[],
        spec, sol_g, ss_g,
        lik_failures[], lik_evals[], solved_at_g,
        data_mat, observables, measurement_error, eff_slv, eff_kw,
        prefilter_spec, trends_record; n_chains=n_chains, manifest=manifest)
    _check_mcmc_health(post_draws_g, "estimate_dsge_bayes"; n_chains=n_chains)
    return res_obj
end

@noinline function _bayes_rwmh_run_chains(
    spec::_CompiledSpec{T}, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta_init::Vector{T}, init_proposal_cov, ll_nl_rwmh,
    data_mat::Matrix{T}, observables::Vector{Symbol}, measurement_error,
    eff_slv_rwmh::Symbol, eff_kw_rwmh::NamedTuple, trends,
    n_draws::Int, burnin::Int, n_chains::Int, keep_burnin::Bool, transform::Bool,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
) where {T<:AbstractFloat}
    if n_chains == 1
        draws, log_posterior, acceptance_rate, _mh_diag = _mh_sample(
            spec, data_mat, param_names, prior, theta_init;
            n_draws=n_draws, burnin=burnin,
            observables=observables,
            measurement_error=measurement_error,
            solver=eff_slv_rwmh, solver_kwargs=eff_kw_rwmh, trends=trends,
            init_proposal_cov=init_proposal_cov, transform=transform,
            ll_fn_override=ll_nl_rwmh, rng=rng)
        if !keep_burnin && burnin > 0
            keep = min(burnin, n_draws - 1)          # always retain ≥1 posterior draw
            draws = draws[keep+1:end, :]
            log_posterior = log_posterior[keep+1:end]
        end
        post_draws_1, post_lp_1 = _post_burnin_slice(draws, log_posterior, 1, burnin, keep_burnin)
        res_obj = _mh_to_bayesian_dsge(draws, log_posterior, acceptance_rate,
                                       prior, param_names, spec,
                                       observables, measurement_error,
                                       eff_slv_rwmh, eff_kw_rwmh,
                                       _mh_diag.n_failed, _mh_diag.n_evals, data_mat,
                                       prefilter_spec, trends_record;
                                       n_chains=1, manifest=manifest,
                                       post_draws=post_draws_1, post_log_posterior=post_lp_1)
        _check_mcmc_health(post_draws_1, "estimate_dsge_bayes"; n_chains=1)
        return res_obj
    else
        # Multi-chain parallel RWMH with deterministic per-chain seeding (#948)
        chain_seeds = rand(rng, UInt64, n_chains)
        n_p = length(param_names)
        chain_draws = Vector{Matrix{T}}(undef, n_chains)
        chain_lps = Vector{Vector{T}}(undef, n_chains)
        chain_accs = Vector{T}(undef, n_chains)
        chain_fails = zeros(Int, n_chains)
        chain_evals = zeros(Int, n_chains)

        function _run_mh_chain!(c::Int)
            c_rng = Random.Xoshiro(chain_seeds[c])
            th_c = copy(theta_init)
            if c > 1
                for i in 1:n_p
                    lo, hi = prior.lower[i], prior.upper[i]
                    span = isfinite(lo) && isfinite(hi) ? (hi - lo) : max(abs(theta_init[i]), one(T))
                    delta = T(0.02) * span * randn(c_rng, T)
                    cand = theta_init[i] + delta
                    margin = T(1e-6) * span
                    if isfinite(lo)
                        cand = max(cand, lo + margin)
                    end
                    if isfinite(hi)
                        cand = min(cand, hi - margin)
                    end
                    th_c[i] = cand
                end
            end
            d_c, lp_c, acc_c, diag_c = _mh_sample(
                spec, data_mat, param_names, prior, th_c;
                n_draws=n_draws, burnin=burnin,
                observables=observables,
                measurement_error=measurement_error,
                solver=eff_slv_rwmh, solver_kwargs=eff_kw_rwmh, trends=trends,
                init_proposal_cov=init_proposal_cov, transform=transform,
                ll_fn_override=ll_nl_rwmh, rng=c_rng)
            if !keep_burnin && burnin > 0
                keep = min(burnin, n_draws - 1)
                d_c = d_c[keep+1:end, :]
                lp_c = lp_c[keep+1:end]
            end
            chain_draws[c] = d_c
            chain_lps[c] = lp_c
            chain_accs[c] = acc_c
            chain_fails[c] = diag_c.n_failed
            chain_evals[c] = diag_c.n_evals
        end

        _parallel_for(_run_mh_chain!, n_chains; max_threads=_default_qz_threads())

        draws = reduce(vcat, chain_draws)
        log_posterior = reduce(vcat, chain_lps)
        acceptance_rate = mean(chain_accs)
        post_draws_mc, post_lp_mc = _post_burnin_slice(draws, log_posterior, n_chains, burnin, keep_burnin)
        res_obj = _mh_to_bayesian_dsge(draws, log_posterior, acceptance_rate,
                                       prior, param_names, spec,
                                       observables, measurement_error,
                                       eff_slv_rwmh, eff_kw_rwmh,
                                       sum(chain_fails), sum(chain_evals), data_mat,
                                       prefilter_spec, trends_record;
                                       n_chains=n_chains, manifest=manifest,
                                       post_draws=post_draws_mc, post_log_posterior=post_lp_mc)
        _check_mcmc_health(post_draws_mc, "estimate_dsge_bayes"; n_chains=n_chains)
        return res_obj
    end
end

@noinline function _bayes_dispatch_rwmh_adaptive(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, trends,
    n_draws::Int, burnin::Int, n_chains::Int, keep_burnin::Bool, transform::Bool,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    return _bayes_rwmh_run_chains(
        spec, param_names, prior, theta0_sorted, nothing, nothing,
        data_mat, observables, measurement_error, solver, solver_kwargs, trends,
        n_draws, burnin, n_chains, keep_burnin, transform,
        prefilter_spec, trends_record, manifest, rng)
end

@noinline function _bayes_dispatch_rwmh_det_nl(
    spec::_CompiledSpec, param_names::Vector{Symbol}, prior::DSGEPrior,
    theta0_sorted::AbstractVector, data_mat::AbstractMatrix, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple, filter::Symbol, trends,
    n_draws::Int, burnin::Int, n_chains::Int, keep_burnin::Bool, transform::Bool,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
)
    ll_nl_rwmh = _build_nonlinear_likelihood_fn(spec, param_names, data_mat, observables,
                                                measurement_error, solver, solver_kwargs, filter;
                                                trends=trends)
    eff_slv_rwmh = solver === :gensys ? :perturbation : solver
    eff_kw_rwmh = solver === :gensys ?
                  merge((order=(filter === :ckf ? 3 : 2),), solver_kwargs) : solver_kwargs
    return _bayes_rwmh_run_chains(
        spec, param_names, prior, theta0_sorted, nothing, ll_nl_rwmh,
        data_mat, observables, measurement_error, eff_slv_rwmh, eff_kw_rwmh, trends,
        n_draws, burnin, n_chains, keep_burnin, transform,
        prefilter_spec, trends_record, manifest, rng)
end

@noinline function _bayes_dispatch_rwmh_mode(
    spec::_CompiledSpec{T}, param_names::Vector{Symbol}, prior::DSGEPrior,
    priors::Dict{Symbol,<:Distribution}, theta0_sorted::Vector{T},
    data_mat::Matrix{T}, observables::Vector{Symbol}, measurement_error,
    solver::Symbol, solver_kwargs::NamedTuple, trends,
    n_draws::Int, burnin::Int, n_chains::Int, keep_burnin::Bool, transform::Bool,
    prefilter_spec, trends_record, manifest, rng::AbstractRNG,
) where {T<:AbstractFloat}
    pm = estimate_mode(spec, data_mat, theta0_sorted;
                       priors=priors, observables=observables,
                       measurement_error=measurement_error,
                       solver=solver, solver_kwargs=solver_kwargs,
                       trends=trends)
    c2 = T(2.38)^2 / T(length(param_names))
    inv_H_prop = copy(pm.inv_hessian)
    if !all(isfinite, inv_H_prop)
        d_pm = length(param_names)
        inv_H_prop = zeros(T, d_pm, d_pm)
        for i in 1:d_pm
            v_i = pm.inv_hessian[i, i]
            inv_H_prop[i, i] = (isfinite(v_i) && v_i > zero(T)) ? v_i : T(0.05)^2
        end
    end
    init_proposal_cov = c2 .* inv_H_prop
    theta_init = pm.mode
    if transform
        # The walk runs in y-space: map the θ-space covariance through
        # the inverse Jacobian at the mode, Σ_y = D⁻¹ Σ_θ D⁻¹
        pt = ParameterTransform(prior.lower, prior.upper)
        y_mode = to_unconstrained(pt, pm.mode)
        D = transform_jacobian(pt, y_mode)
        Dinv = Diagonal([D[i, i] != 0 ? 1 / D[i, i] : one(T)
                         for i in 1:size(D, 1)])
        init_proposal_cov = Matrix{T}(Dinv * init_proposal_cov * Dinv)
    end
    return _bayes_rwmh_run_chains(
        spec, param_names, prior, theta_init, init_proposal_cov, nothing,
        data_mat, observables, measurement_error, solver, solver_kwargs, trends,
        n_draws, burnin, n_chains, keep_burnin, transform,
        prefilter_spec, trends_record, manifest, rng)
end

const _BAYES_SAMPLER_DISPATCH = Dict{Symbol,Function}(
    :ha            => _bayes_dispatch_ha,
    :smc_kalman    => _bayes_dispatch_smc_kalman,
    :smc_det_nl    => _bayes_dispatch_smc_det_nl,
    :smc_pf        => _bayes_dispatch_smc_pf,
    :smc2_det_nl   => _bayes_dispatch_smc2_det_nl,
    :smc2_pf       => _bayes_dispatch_smc2_pf,
    :grad          => _bayes_dispatch_grad,
    :rwmh_adaptive => _bayes_dispatch_rwmh_adaptive,
    :rwmh_det_nl   => _bayes_dispatch_rwmh_det_nl,
    :rwmh_mode     => _bayes_dispatch_rwmh_mode,
)

@noinline function _estimate_dsge_bayes_spec_impl(
    spec::_CompiledSpec{T}, data::AbstractMatrix, theta0,
    priors::Dict{Symbol,<:Distribution}, method, observables::Vector{Symbol},
    n_particles::Int, n_mh_steps::Int, n_blocks::Int, block_strategy::Symbol,
    fixed_blocks, mutation::Symbol, filter::Symbol, n_draws, burnin,
    n_chains::Int, keep_burnin::Bool, ess_target::Float64, measurement_error,
    prefilter::Symbol, hp_lambda::Real, observation_trends, warn_trends::Bool,
    likelihood::Symbol, solver::Symbol, solver_kwargs::NamedTuple,
    delayed_acceptance, screen_method::Symbol, n_screen,
    max_stages::Int, min_dphi::Real, proposal::Symbol, transform::Bool,
    step_size::Real, n_leapfrog::Int, adapt_delta, max_tree_depth::Int,
    mass_matrix::Symbol, seed, rng::AbstractRNG, kwargs,
) where {T<:AbstractFloat}
    # Empty-residual / non-RA families have no gensys state space; falling
    # through to the RA Kalman path is a silent wrong likelihood (#649 / MSR-07).
    _require_estimable_spec(:estimate_dsge_bayes, spec)
    n_chains >= 1 || throw(ArgumentError("n_chains must be >= 1, got $n_chains"))
    n_blocks >= 1 || throw(ArgumentError("n_blocks must be >= 1, got $n_blocks"))
    if n_screen !== nothing && n_screen < 1
        throw(ArgumentError("n_screen must be >= 1, got $n_screen"))
    end
    rng = _resolve_repro_rng(rng, seed)

    if _spec_has_household(spec)
        return (_BAYES_SAMPLER_DISPATCH[:ha](
            spec, data, theta0, priors, method, observables, n_draws, burnin,
            n_chains, n_mh_steps, n_blocks, ess_target, measurement_error,
            prefilter, observation_trends, keep_burnin, solver, solver_kwargs,
            likelihood, delayed_acceptance, filter, mutation, proposal, transform,
            max_stages, min_dphi, rng, seed, kwargs,
        ))::BayesianDSGE{T}
    end

    isempty(kwargs) || throw(ArgumentError(
        "estimate_dsge_bayes: unsupported keyword(s) for RA specs: $(join(keys(kwargs), ", "))"))
    method = method === nothing ? :smc : method
    defs = _resolve_bayes_defaults(false, method, n_draws, burnin)
    n_draws = defs.n_draws
    burnin = defs.burnin

    # ── 1. Build DSGEPrior from priors dict (bounds inferred from support) ─
    prior = _build_bayes_prior(priors)

    # ── 2. Sort param_names to match DSGEPrior ordering ──────────────────
    param_names = prior.param_names  # already sorted by DSGEPrior constructor

    # Resolve theta0: Dict/NamedTuple by name (order-independent), or a positional
    # vector in sorted prior-key order with length validation (E-12 / #136).
    theta0_sorted = _resolve_theta0(theta0, param_names, T)

    # ── 3. Handle observables ────────────────────────────────────────────
    if isempty(observables)
        observables = copy(spec.endog)
    end
    n_obs = length(observables)

    # ── 4. Data handling: resolve orientation by matching n_obs (E-18 / #142) ─
    # Public convention is T×n; Kalman/PF expect n_obs × T_obs internally.
    data_mat = _orient_data(data, n_obs, T)

    # ── 4a. Observation handling for trending data (T240 / #339) ─────────
    # Prefilter first (it changes the sample), then build the measurement-equation
    # trends, then warn only if the user did neither.
    prefilter_spec = nothing
    if prefilter !== :none
        data_mat, prefilter_spec = apply_prefilter(data_mat, prefilter;
                                                   observables=observables,
                                                   lambda=hp_lambda)
    end

    trends = observation_trends === nothing ? nothing :
             _build_observation_trends(observation_trends, observables, T)
    _validate_trend_params(trends, spec)
    trends_record = trends   # what the user asked for, even if pre-subtracted below

    if warn_trends && prefilter === :none && trends === nothing
        _warn_untransformed_trends(data_mat, observables)
    end

    # Resolve :auto measurement error against data variance (per-observable). (#141/T042)
    measurement_error = _resolve_measurement_error(measurement_error, data_mat, observables)

    # Stochastic-singularity guard: with no measurement error and more observables than
    # structural shocks, the model-implied observation covariance is singular. Checked
    # eagerly here (spec.n_exog is exact and free) because the sampler closures would
    # otherwise swallow the builder-thrown error via their per-θ catch. (#141/T042)
    if measurement_error === nothing && n_obs > spec.n_exog
        throw(StochasticSingularityError(
            "$n_obs observables exceed $(spec.n_exog) structural shocks; the model-implied " *
            "observation covariance is singular and the likelihood is ill-defined. " *
            "Add measurement error (measurement_error=:auto or a vector of SDs) or " *
            "reduce the number of observables."))
    end

    # ── 5. Validate method / proposal / filter / mutation ────────────────
    if method ∉ (:smc, :smc2, :rwmh, :nuts, :hmc)
        throw(ArgumentError("method must be :smc, :smc2, :rwmh, :nuts, or :hmc, got :$method"))
    end
    if method ∉ (:rwmh, :nuts, :hmc) && n_chains > 1
        throw(ArgumentError("n_chains > 1 is only supported for method=:rwmh, :nuts, or :hmc, got method=:$method"))
    end
    if method ∉ (:smc, :smc2) && n_blocks > 1
        throw(ArgumentError("n_blocks > 1 is only supported for method=:smc and method=:smc2, got method=:$method"))
    end
    if proposal ∉ (:adaptive, :mode)
        throw(ArgumentError("proposal must be :adaptive or :mode, got :$proposal"))
    end
    if filter ∉ (:auto, :kalman, :bootstrap, :inversion, :qkf, :ckf, :tpf)
        throw(ArgumentError(
            "filter must be :auto, :kalman, :bootstrap, :inversion, :qkf, :ckf, or :tpf, got :$filter"))
    end
    if mutation ∉ (:rwmh, :mala, :hmc)
        throw(ArgumentError("mutation must be :rwmh, :mala, or :hmc, got :$mutation"))
    end
    if !(delayed_acceptance isa Bool || delayed_acceptance in (:pf, :kalman))
        throw(ArgumentError("delayed_acceptance must be Bool, :pf, or :kalman, got :$delayed_acceptance"))
    end
    if screen_method ∉ (:pf, :kalman)
        throw(ArgumentError("screen_method must be :pf or :kalman, got :$screen_method"))
    end

    # Filter-specific guards
    is_det_nl_filter = filter in (:inversion, :qkf, :ckf)
    is_pf_filter = (method == :smc2 && !is_det_nl_filter) || filter in (:bootstrap, :tpf)
    if filter === :inversion
        n_obs == spec.n_exog || throw(ArgumentError(
            "estimate_dsge_bayes: filter=:inversion requires n_obs == n_exog (got $n_obs observables vs $(spec.n_exog) shocks)."))
        (measurement_error === nothing || all(iszero, measurement_error)) || throw(ArgumentError(
            "estimate_dsge_bayes: filter=:inversion requires zero measurement_error (H == 0)."))
    end

    # ── 5a. Observation trends vs. the particle-filter path ──────────────
    # The :smc2 particle filter has no per-θ data hook; fixed (all-numeric) trends are
    # therefore removed from the data up front, while θ-dependent trends are rejected
    # with guidance rather than silently ignored.
    if trends !== nothing && is_pf_filter
        _has_estimated_terms(trends) && throw(ArgumentError(
            "observation_trends with parameter symbols $(_trend_param_symbols(trends)) " *
            "requires a deterministic filter (:kalman/:inversion/:qkf/:ckf); method=:$(method) " *
            "with a particle filter cannot re-evaluate the trend per draw. Fix the coefficients " *
            "numerically or switch method/filter."))
        data_mat = data_mat .- _trend_matrix(trends, spec.param_values, size(data_mat, 2), T)
        trends = nothing
    end

    # Particle filter requires strictly positive-definite H even when n_obs <= n_exog (#1000)
    if is_pf_filter && (measurement_error === nothing || any(x -> x <= 0, measurement_error))
        throw(ArgumentError(
            "estimate_dsge_bayes: particle filter (method=:smc2 / filter=:bootstrap|:tpf) requires strictly " *
            "positive measurement_error (H must be positive definite even when n_obs <= n_exog). " *
            "Pass measurement_error=:auto or a vector of positive SDs."))
    end

    # ── 6. Dispatch to sampler via compiler firewall ─────────────────────
    da_manifest = delayed_acceptance isa Symbol ? String(delayed_acceptance) : delayed_acceptance
    manifest = _dsge_bayes_manifest(; seed=seed, method=method,
        n_particles=n_particles, n_draws=n_draws,
        n_mh_steps=n_mh_steps, burnin=burnin, ess_target=ess_target,
        solver=solver, solver_kwargs=solver_kwargs, theta0=theta0_sorted,
        keep_burnin=keep_burnin, transform=transform, proposal=proposal,
        rng=rng, data=data_mat, spec=spec,
        extra=Dict{String,Any}("n_blocks" => n_blocks,
                               "n_chains" => n_chains,
                               "delayed_acceptance" => da_manifest,
                               "screen_method" => String(screen_method),
                               "filter" => String(filter),
                               "mutation" => String(mutation),
                               "n_screen" => n_screen,
                               "max_stages" => max_stages,
                               "min_dphi" => Float64(min_dphi),
                               "step_size" => Float64(step_size),
                               "n_leapfrog" => n_leapfrog,
                               "adapt_delta" => adapt_delta === nothing ? nothing : Float64(adapt_delta),
                               "max_tree_depth" => max_tree_depth,
                               "mass_matrix" => String(mass_matrix)))

    if method === :smc
        if is_det_nl_filter
            return (_BAYES_SAMPLER_DISPATCH[:smc_det_nl](
                spec, param_names, prior, theta0_sorted, data_mat, observables,
                measurement_error, solver, solver_kwargs, filter, trends,
                n_draws, n_mh_steps, ess_target, n_blocks, block_strategy,
                fixed_blocks, mutation, max_stages, min_dphi,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        elseif filter in (:bootstrap, :tpf)
            return (_BAYES_SAMPLER_DISPATCH[:smc_pf](
                spec, param_names, prior, theta0_sorted, data_mat, observables,
                measurement_error, solver, solver_kwargs, filter,
                n_draws, n_particles, n_mh_steps, ess_target, n_blocks,
                block_strategy, fixed_blocks, delayed_acceptance, screen_method,
                n_screen, max_stages, min_dphi,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        else
            return (_BAYES_SAMPLER_DISPATCH[:smc_kalman](
                spec, param_names, prior, theta0_sorted, data_mat, observables,
                measurement_error, solver, solver_kwargs, trends,
                n_draws, n_mh_steps, ess_target, n_blocks, block_strategy,
                fixed_blocks, mutation, max_stages, min_dphi,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        end
    elseif method === :smc2
        if is_det_nl_filter
            return (_BAYES_SAMPLER_DISPATCH[:smc2_det_nl](
                spec, param_names, prior, theta0_sorted, data_mat, observables,
                measurement_error, solver, solver_kwargs, filter, trends,
                n_draws, n_mh_steps, ess_target, n_blocks, block_strategy,
                fixed_blocks, mutation, max_stages, min_dphi,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        else
            return (_BAYES_SAMPLER_DISPATCH[:smc2_pf](
                spec, param_names, prior, theta0_sorted, data_mat, observables,
                measurement_error, solver, solver_kwargs, filter,
                n_draws, n_particles, n_mh_steps, ess_target, n_blocks,
                block_strategy, fixed_blocks, delayed_acceptance, screen_method,
                n_screen, max_stages, min_dphi,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        end
    elseif method === :nuts || method === :hmc
        return (_BAYES_SAMPLER_DISPATCH[:grad](
            spec, param_names, prior, theta0_sorted, data_mat, observables,
            measurement_error, solver, solver_kwargs, filter, is_det_nl_filter,
            trends, method, n_draws, burnin, n_chains, keep_burnin,
            step_size, n_leapfrog, adapt_delta, max_tree_depth, mass_matrix,
            prefilter_spec, trends_record, manifest, rng,
        ))::BayesianDSGE{T}
    else  # :rwmh
        if proposal === :mode && !is_det_nl_filter
            return (_BAYES_SAMPLER_DISPATCH[:rwmh_mode](
                spec, param_names, prior, priors, theta0_sorted, data_mat,
                observables, measurement_error, solver, solver_kwargs, trends,
                n_draws, burnin, n_chains, keep_burnin, transform,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        elseif is_det_nl_filter
            return (_BAYES_SAMPLER_DISPATCH[:rwmh_det_nl](
                spec, param_names, prior, theta0_sorted, data_mat,
                observables, measurement_error, solver, solver_kwargs, filter, trends,
                n_draws, burnin, n_chains, keep_burnin, transform,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        else
            return (_BAYES_SAMPLER_DISPATCH[:rwmh_adaptive](
                spec, param_names, prior, theta0_sorted, data_mat,
                observables, measurement_error, solver, solver_kwargs, trends,
                n_draws, burnin, n_chains, keep_burnin, transform,
                prefilter_spec, trends_record, manifest, rng,
            ))::BayesianDSGE{T}
        end
    end
end

# =============================================================================
# Main public API
# =============================================================================

"""
    estimate_dsge_bayes(spec, data, θ0; priors, method=:smc, ...) → BayesianDSGE

Bayesian estimation of DSGE model parameters via Sequential Monte Carlo (SMC),
SMC², or Random-Walk Metropolis-Hastings (RWMH).

# Arguments
- `spec::_CompiledSpec{T}` — compiled model specification from `@model` macro
- `data::AbstractMatrix` — observed data in `T×n` (time in rows, variables in columns),
  the package convention; orientation is resolved by matching a dimension to the number
  of observables (an `n×T` matrix is accepted and transposed internally).
- `θ0` — initial parameter guess. Preferred: a `Dict{Symbol}`/`NamedTuple` keyed by
  parameter name (order-independent). A positional `AbstractVector` is also accepted but
  **must be in sorted (alphabetical) prior-key order** and its length must equal the
  number of estimated parameters (otherwise an informative `ArgumentError` is thrown).

# Keyword Arguments
- `priors::Dict{Symbol,<:Distribution}` — prior distributions keyed by parameter name
- `method::Symbol=:smc` — estimation method: `:smc`, `:smc2`, or `:rwmh`.
  Representative-agent default is `:smc`. `HouseholdSystem` defaults to `:rwmh`
  (RWMH) when `method` is omitted, so existing HA callers keep their sampler;
  pass `method=:smc` explicitly to run HA SMC. `:smc2` is not implemented for HA.
- `observables::Vector{Symbol}=Symbol[]` — which endogenous variables are observed
  (default: all `spec.endog`)
- `n_draws` — number of outer SMC particles (for `:smc` and `:smc2`; default `5000`
  for representative-agent specs and `500` for `HouseholdSystem`) or total draws
  for `:rwmh` (including burnin; default `10000` for RA and `5000` for HA).
- `n_particles::Int=500` — number of inner PF particles (for `:smc2` only)
- `n_mh_steps::Int=1` — MH mutation steps per SMC stage
- `n_blocks::Int=1` — number of randomized parameter blocks per SMC/SMC² mutation stage
  (Herbst & Schorfheide 2014 §3.3). When `n_blocks > 1`, parameters are randomly
  partitioned at each stage and mutated block-by-block using conditional covariance
  proposals `Σ_{b|-b}`, maintaining high acceptance in medium/large-scale DSGE models.
- `burnin` — burn-in draws discarded from `:rwmh` output; the posterior uses
  `n_draws - burnin`. Default `5000` (RA) / `1000` (HA).
- `n_chains::Int=1` — number of independent RWMH chains run in parallel (`method=:rwmh` only);
  when `n_chains > 1`, draws are stacked vertically (`n_chains * retained` rows) and
  [`mcmc_diagnostics`](@ref) computes true multi-chain split-R̂ and ESS across `2 * n_chains`
  half-chains.
- `keep_burnin::Bool=false` — if true, retain the full `:rwmh` chain (e.g. for trace plots)
- `ess_target::Float64=0.5` — target ESS fraction for adaptive tempering
- `measurement_error::Union{Nothing,Symbol,Vector{<:Real}}=nothing` — measurement error SDs;
  `nothing` means zero ME (requires `n_obs ≤ n_shocks`, else a `StochasticSingularityError`
  is thrown); `:auto` adds per-observable ME at 10% of each series' variance with a warning
- `prefilter::Symbol=:none` — built-in observable transform applied before estimation
  (`:none`, `:demean`, `:first_difference`, `:linear_detrend`, `:hp`); the applied transform
  is recorded on `result.prefilter` so forecasts can be mapped back with
  [`invert_prefilter`](@ref). See [`apply_prefilter`](@ref).
- `hp_lambda::Real=1600` — HP smoothing parameter used when `prefilter=:hp`
- `observation_trends=nothing` — deterministic trends in the measurement equation,
  `yₜ = d + Z sₜ + trendₜ + vₜ`. A `Dict{Symbol}` keyed by observable whose values are a
  `Real`/`Symbol` (linear term), a `NamedTuple` of `constant`/`linear`/`quadratic`, or a
  tuple read in that order. `Symbol` coefficients name **declared model parameters** and are
  therefore estimated whenever they are given a prior.
  Estimated (symbolic) trends require a Kalman method (`:smc`/`:rwmh`).
- `warn_trends::Bool=true` — emit the [`detect_trend`](@ref) guidance warning when strongly
  trending observables are estimated with no prefilter and no observation trends
- `likelihood::Symbol=:auto` — likelihood evaluation method (currently auto = Kalman)
- `solver::Symbol=:gensys` — DSGE solver method
- `solver_kwargs::NamedTuple=NamedTuple()` — additional solver keyword arguments
- `delayed_acceptance::Bool=false` — enable single-solve two-stage delayed acceptance MH
  for `:smc2` (Christen & Fox 2005). Solves the DSGE model at most once per proposal and
  pre-screens with a cheap bootstrap PF (`n_screen` particles) before running the full PF
  on the same state space, preserving exact posterior detailed balance.
- `n_screen::Union{Nothing,Int}=nothing` — particles for screening PF (only used when
  `delayed_acceptance=true`). Default `nothing` auto-sizes to
  `clamp(n_particles ÷ 5, 20, n_particles ÷ 2)` for `n_particles > 20` (or
  `max(5, n_particles ÷ 2)` for `n_particles <= 20`). Emits a warning if an explicit
  `n_screen >= n_particles` is provided.
- `max_stages::Int=500` — hard cap on adaptive-tempering stages (`:smc`/`:smc2`); exceeding
  it raises an error, guarding a degenerate likelihood that never advances φ→1 (Herbst &
  Schorfheide 2016 use ~200–500 fixed stages)
- `min_dphi::Real=1e-10` — minimum tempering step (`:smc`/`:smc2`); if the adaptive Δφ falls
  below this while φ<1, estimation aborts with an informative error rather than spinning. The
  default is deliberately small: informative likelihoods legitimately take small first steps
  (e.g. ~1e-8), so this only trips on genuine numerical degeneracy (the bisection returning
  ~1e-12); `max_stages` is the primary loop bound
- `proposal::Symbol=:adaptive` — RWMH proposal initialization (`:rwmh` only). `:adaptive`
  keeps the current behavior (identity proposal, adapted along the chain). `:mode` first
  runs [`estimate_mode`](@ref) and seeds the chain at the mode with proposal covariance
  `c²·H⁻¹` where `c = 2.38/√d` (Roberts & Rosenthal 2001 optimal scaling) and `H` is the
  negative-log-posterior Hessian at the mode.
- `transform::Bool=true` — RWMH walks in the prior-transformed unconstrained space
  (`:rwmh` only): log for positive supports, logit for bounded intervals, with the
  log-Jacobian added to the target so the θ-space posterior is preserved. No proposal
  is ever wasted outside the parameter support. `transform=false` restores the
  natural-space walk.
- `rng::AbstractRNG=Random.default_rng()` — random number generator
- `seed::Union{Nothing,Integer}=nothing` — if given, owns the RNG (a fresh
  `Xoshiro(seed)`) and records it on `result.manifest` so
  [`reproduce`](@ref) can re-run bit-for-bit. `seed` wins when both `seed` and
  `rng` are passed.

# HA specs
`HouseholdSystem` models re-solve the HA steady state and linearize at each draw,
then evaluate the Kalman filter on the reduced system (Auclert et al. 2021).
Estimation requires exactly one `HouseholdSystem` and no other agent systems;
multi-population estimation is out of scope. Additional keywords (accepted
only for HA specs; RA specs reject them):

- `ha_method::Symbol=:ssj` — HA solution method (`:ssj` or `:reiter`). Stored on
  the result as `solver` (the effective solver; the RA `solver` keyword is rejected).
- `ha_kwargs::NamedTuple=(T_horizon=300, n_reduced=15)` — forwarded to `solve`.
  `T_horizon` is the sequence-space (SSJ) truncation length: HA Jacobians must
  decay before this horizon or the model-implied autocovariances (and hence the
  Kalman likelihood) are biased. The default of 300 follows Auclert, Bardóczy,
  Rognlie & Straub (2021); too-small values (e.g. 50) truncate persistent HA
  dynamics, while larger horizons cost more (Jacobian construction scales with
  the horizon). User-overridable.
- `proposal_scale::Float64=0.01` — initial RWMH proposal scale (σ² for the
  proposal covariance)
- `adapt_interval::Int=100` — adapt the RWMH proposal covariance every N draws
  (during burn-in only)

Measurement error (`measurement_error`) keeps the same meanings as for
representative-agent specs: `nothing` is zero ME, `:auto` adds per-observable ME
at 10% of each series' variance (with a warning), and a vector supplies SDs.
The HA difference is timing: zero ME with `n_obs > n_shocks` raises
`StochasticSingularityError` on the **first likelihood evaluation** rather than
eagerly at entry (HA has no cheap pre-solve shock count). HA does not support
`prefilter`, `observation_trends`, `keep_burnin`, `solver`, `solver_kwargs`,
`likelihood`, `delayed_acceptance`, or `transform=false`.

# Returns
`BayesianDSGE{T}` containing posterior draws, log posterior, marginal likelihood, etc.

# References
- Herbst, E. & Schorfheide, F. (2014). Sequential Monte Carlo Sampling for DSGE Models.
  *Journal of Applied Econometrics*, 29(7), 1073-1098.
- An, S. & Schorfheide, F. (2007). Bayesian Analysis of DSGE Models.
  *Econometric Reviews*, 26(2-4), 113-172.
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375-2408.
"""
function estimate_dsge_bayes(spec::_CompiledSpec{T}, data::AbstractMatrix,
                              theta0::Union{AbstractVector{<:Real},
                                            AbstractDict{Symbol,<:Real},NamedTuple};
                              priors::Dict{Symbol,<:Distribution},
                              method::Union{Symbol,Nothing}=nothing,
                              observables::Vector{Symbol}=Symbol[],
                              n_particles::Int=500,
                              n_mh_steps::Int=1,
                              n_blocks::Int=1,
                              block_strategy::Symbol=:random,
                              fixed_blocks::Union{Nothing,Vector{Vector{Int}}}=nothing,
                              mutation::Symbol=:rwmh,
                              filter::Symbol=:auto,
                              n_draws::Union{Nothing,Int}=nothing,
                              burnin::Union{Nothing,Int}=nothing,
                              n_chains::Int=1,
                              keep_burnin::Bool=false,
                              ess_target::Float64=0.5,
                              measurement_error::Union{Nothing,Symbol,Vector{<:Real}}=nothing,
                              prefilter::Symbol=:none,
                              hp_lambda::Real=1600,
                              observation_trends=nothing,
                              warn_trends::Bool=true,
                              likelihood::Symbol=:auto,
                              solver::Symbol=:gensys,
                              solver_kwargs::NamedTuple=NamedTuple(),
                              delayed_acceptance::Union{Bool,Symbol}=false,
                              screen_method::Symbol=:pf,
                              n_screen::Union{Nothing,Int}=nothing,
                              max_stages::Int=500, min_dphi::Real=1e-10,
                              proposal::Symbol=:adaptive,
                              transform::Bool=true,
                              step_size::Real=0.0,
                              n_leapfrog::Int=10,
                              adapt_delta::Union{Nothing,Real}=nothing,
                              max_tree_depth::Int=10,
                              mass_matrix::Symbol=:diagonal,
                              seed::Union{Nothing,Integer}=nothing,
                              rng::AbstractRNG=Random.default_rng(),
                              kwargs...) where {T<:AbstractFloat}
    return (Base.inferencebarrier(_estimate_dsge_bayes_spec_impl))(
        spec, data, theta0,
        priors, method, observables, n_particles, n_mh_steps, n_blocks,
        block_strategy, fixed_blocks, mutation, filter, n_draws, burnin,
        n_chains, keep_burnin, ess_target, measurement_error, prefilter,
        hp_lambda, observation_trends, warn_trends, likelihood, solver,
        solver_kwargs, delayed_acceptance, screen_method, n_screen,
        max_stages, min_dphi, proposal, transform, step_size, n_leapfrog,
        adapt_delta, max_tree_depth, mass_matrix, seed, rng, kwargs,
    )::BayesianDSGE{T}
end

# =============================================================================
# Post-burn-in slicing & bound-clamped numerical Hessian helpers (A16, A17)
# =============================================================================

function _post_burnin_slice(draws::Matrix{T}, log_post::Vector{T},
                            n_chains::Int, burnin::Int, keep_burnin::Bool) where {T<:AbstractFloat}
    if !keep_burnin || burnin <= 0
        return draws, log_post
    end
    n_tot = size(draws, 1)
    nc = max(n_chains, 1)
    per_chain = div(n_tot, nc)
    if per_chain * nc != n_tot || burnin >= per_chain
        return draws, log_post
    end
    keep_idx = Int[]
    sizehint!(keep_idx, nc * (per_chain - burnin))
    for c in 1:nc
        base = (c - 1) * per_chain
        for r in (burnin + 1):per_chain
            push!(keep_idx, base + r)
        end
    end
    return draws[keep_idx, :], log_post[keep_idx]
end

"""
    _bounded_numerical_hessian(f, x, lb, ub; eps_step=1e-4, threaded=true) -> Matrix{T}

Compute a finite-difference Hessian of `f` at `x` while clamping every step
strictly inside `(lb, ub)`. Near a parameter boundary (e.g., small shock or
measurement-error SD `σ ≈ 1e-4` with `lb = 0`), steps shrink to `<= 0.25` of
the remaining clearance so points never cross into `-Inf` / `1e10` penalty walls;
at an active boundary, an inward 3-point one-sided stencil is used (A16).
"""
function _bounded_numerical_hessian(f::Function, x::Vector{T},
                                    lb::AbstractVector, ub::AbstractVector;
                                    eps_step::Real=T(1e-4),
                                    threaded::Bool=true) where {T<:AbstractFloat}
    n = length(x)
    H = zeros(T, n, n)
    f0 = T(f(x))
    h = Vector{T}(undef, n)
    dir = zeros(Int, n) # 0 = centered, +1 = inward forward, -1 = inward backward
    for i in 1:n
        lo = T(lb[i])
        hi = T(ub[i])
        dist_lo = isfinite(lo) ? max(x[i] - lo, zero(T)) : T(Inf)
        dist_hi = isfinite(hi) ? max(hi - x[i], zero(T)) : T(Inf)
        h_base = T(eps_step) * max(abs(x[i]), one(T))
        h_lim = min(dist_lo, dist_hi)
        if !isfinite(h_lim)
            h[i] = h_base
            dir[i] = 0
        elseif h_lim > T(1e-12)
            h[i] = min(h_base, T(0.25) * h_lim)
            dir[i] = 0
        else
            # Sitting on a bound: step strictly inward
            dir[i] = dist_hi >= dist_lo ? 1 : -1
            inward_lim = max(dist_lo, dist_hi)
            h[i] = isfinite(inward_lim) ? min(h_base, T(0.25) * max(inward_lim, T(1e-10))) : h_base
        end
    end

    # Diagonal elements (shrink step up to 3× if stepping across an interior indeterminacy wall)
    diag_vals = Vector{T}(undef, n)
    use_thr = threaded && _should_thread() && n >= 2
    _eval_diag = i -> begin
        hi_cur = h[i]
        di_cur = dir[i]
        val = T(NaN)
        for _ in 1:4
            if di_cur == 0
                xp = copy(x); xp[i] += hi_cur
                xm = copy(x); xm[i] -= hi_cur
                fp = T(f(xp)); fm = T(f(xm))
                if isfinite(fp) && isfinite(fm) && (abs(f0) >= T(1e7) || (abs(fp - f0) < T(1e8) && abs(fm - f0) < T(1e8)))
                    val = (fp - T(2) * f0 + fm) / (hi_cur * hi_cur)
                    break
                end
            else
                x1 = copy(x); x1[i] += di_cur * hi_cur
                x2 = copy(x); x2[i] += T(2) * di_cur * hi_cur
                f1 = T(f(x1)); f2 = T(f(x2))
                if isfinite(f1) && isfinite(f2) && (abs(f0) >= T(1e7) || (abs(f1 - f0) < T(1e8) && abs(f2 - f0) < T(1e8)))
                    val = (f0 - T(2) * f1 + f2) / (hi_cur * hi_cur)
                    break
                end
            end
            hi_cur *= T(0.5)
        end
        h[i] = hi_cur
        diag_vals[i] = val
    end
    if use_thr
        _parallel_for(_eval_diag, n)
    else
        for i in 1:n
            _eval_diag(i)
        end
    end
    for i in 1:n
        H[i, i] = diag_vals[i]
    end

    # Off-diagonal pairs
    pairs = Tuple{Int,Int}[]
    sizehint!(pairs, div(n * (n - 1), 2))
    for i in 1:n, j in (i + 1):n
        push!(pairs, (i, j))
    end
    off_vals = Vector{T}(undef, length(pairs))
    _eval_off = k -> begin
        i, j = pairs[k]
        hi_v = h[i]; hj_v = h[j]
        if dir[i] == 0 && dir[j] == 0
            xpp = copy(x); xpp[i] += hi_v; xpp[j] += hj_v
            xpm = copy(x); xpm[i] += hi_v; xpm[j] -= hj_v
            xmp = copy(x); xmp[i] -= hi_v; xmp[j] += hj_v
            xmm = copy(x); xmm[i] -= hi_v; xmm[j] -= hj_v
            off_vals[k] = (T(f(xpp)) - T(f(xpm)) - T(f(xmp)) + T(f(xmm))) / (T(4) * hi_v * hj_v)
        else
            si = dir[i] == 0 ? 1 : dir[i]
            sj = dir[j] == 0 ? 1 : dir[j]
            xij = copy(x); xij[i] += si * hi_v; xij[j] += sj * hj_v
            xi = copy(x); xi[i] += si * hi_v
            xj = copy(x); xj[j] += sj * hj_v
            off_vals[k] = (T(f(xij)) - T(f(xi)) - T(f(xj)) + f0) / (T(si * sj) * hi_v * hj_v)
        end
    end
    if use_thr && !isempty(pairs)
        _parallel_for(_eval_off, length(pairs))
    else
        for k in eachindex(pairs)
            _eval_off(k)
        end
    end
    for (k, (i, j)) in enumerate(pairs)
        H[i, j] = off_vals[k]
        H[j, i] = off_vals[k]
    end
    return H
end

# =============================================================================
# Posterior mode finding + Laplace marginal likelihood (Dynare-style workflow)
# =============================================================================

@noinline function _estimate_mode_spec_impl(
    spec::_CompiledSpec{T}, data::AbstractMatrix, theta0,
    priors::Dict{Symbol,<:Distribution}, observables::Vector{Symbol},
    measurement_error, solver::Symbol, solver_kwargs::NamedTuple,
    trends, transform::Bool, optimizer, f_reltol::Real, max_iter::Int,
) where {T<:AbstractFloat}
    _require_estimable_spec(:estimate_mode, spec)
    prior = _build_bayes_prior(priors)
    param_names = prior.param_names
    d = length(param_names)
    # theta0 accepted as a Dict/NamedTuple (order-independent) or a length-validated
    # positional vector in sorted prior-key order (#136); data resolved by matching a
    # dimension to n_obs, never by a rows-vs-cols guess (#142).
    theta0_resolved = _resolve_theta0(theta0, param_names, T)

    if isempty(observables)
        observables = copy(spec.endog)
    end
    data_mat = _orient_data(data, length(observables), T)

    # Resolve measurement_error=:auto before building likelihood (#1000)
    measurement_error = _resolve_measurement_error(measurement_error, data_mat, observables)
    if measurement_error === nothing && length(observables) > spec.n_exog
        throw(StochasticSingularityError(
            "$(length(observables)) observables exceed $(spec.n_exog) structural shocks; " *
            "add measurement_error=:auto or a vector of positive SDs, or reduce observables."))
    end

    # Same likelihood closure the samplers use, so mode and chain see identical evaluations
    ll_fn = _build_likelihood_fn(spec, param_names, data_mat, observables,
                                 measurement_error, solver, solver_kwargs;
                                 trends=trends)

    penalty = T(1e10)
    function logpost(theta::Vector{T})
        lp = _log_prior(theta, prior)
        isfinite(lp) || return -penalty
        ll = ll_fn(theta)
        isfinite(ll) || return -penalty
        return ll + lp
    end

    # Nudge θ0 strictly inside the prior support so the transform is finite
    theta_start = copy(theta0_resolved)
    for i in 1:d
        lo, hi = prior.lower[i], prior.upper[i]
        span = isfinite(lo) && isfinite(hi) ? hi - lo : one(T)
        margin = T(1e-8) * span
        if isfinite(lo) && theta_start[i] <= lo
            theta_start[i] = lo + margin
        end
        if isfinite(hi) && theta_start[i] >= hi
            theta_start[i] = hi - margin
        end
    end

    local res, theta_star
    if transform
        pt = ParameterTransform(prior.lower, prior.upper)
        phi0 = to_unconstrained(pt, theta_start)
        obj_phi = phi -> -logpost(to_constrained(pt, phi))
        res = _minimize_unconstrained(obj_phi, phi0; method=optimizer, ad=:auto,
                                      f_reltol=T(f_reltol), iterations=max_iter)
        theta_star = to_constrained(pt, res.minimizer)
    else
        obj = theta -> -logpost(Vector{T}(theta))
        res = _minimize_unconstrained(obj, theta_start; method=optimizer, ad=:auto,
                                      f_reltol=T(f_reltol), iterations=max_iter)
        theta_star = Vector{T}(res.minimizer)
    end

    ll_star = ll_fn(theta_star)
    lpost_star = logpost(theta_star)

    # Hessian of the NEGATIVE log posterior at the mode, in the natural space.
    # ForwardDiff first (fast if the likelihood path is Dual-compatible), falling
    # back to bound-clamped finite differences (the QZ-based solvers are not; A16).
    negpost = theta -> -logpost(Vector{T}(theta))
    H = try
        ForwardDiff.hessian(negpost, theta_star)
    catch e
        (e isa MethodError || e isa DomainError || _benign_solve_error(e)) || rethrow(e)
        _bounded_numerical_hessian(negpost, theta_star, prior.lower, prior.upper;
                                   eps_step=T(1e-4), threaded=true)
    end
    H = Matrix{T}((H + H') / 2)

    Hh = Hermitian(H)
    hessian_ok = all(isfinite, H) && isposdef(Hh)
    local inv_H, laplace_log_ml
    if hessian_ok
        inv_H = Matrix{T}(robust_inv(Hh))
        laplace_log_ml = lpost_star + T(d) / 2 * log(T(2) * T(pi)) - logdet_safe(H) / 2
    else
        @warn "estimate_mode: Hessian at the mode is not finite positive definite; " *
              "Laplace log-ML set to NaN and non-positive/unidentified diagonal variances set to NaN"
        diag_fallback = fill(T(NaN), d)
        for i in 1:d
            hii = H[i, i]
            if isfinite(hii) && hii > zero(T)
                diag_fallback[i] = one(T) / hii
            end
        end
        inv_H = Matrix{T}(Diagonal(diag_fallback))
        laplace_log_ml = T(NaN)
    end

    conv = res.converged
    iters = res.iterations
    if !conv
        _warn_nonconvergence("estimate_mode", iters, max_iter; metric=res.minimum)
    end

    return PosteriorMode{T}(theta_star, inv_H, H, lpost_star, ll_star,
                            laplace_log_ml, param_names,
                            conv, iters)
end

"""
    estimate_mode(spec, data, θ0; priors, kwargs...) → PosteriorMode

Find the posterior mode of a DSGE model by numerically maximizing
`log p(θ|Y) ∝ log L(θ) + log π(θ)`, and compute the Laplace approximation of
the log marginal likelihood plus the inverse Hessian at the mode (the
asymptotic posterior covariance, usable as an RWMH proposal via
`estimate_dsge_bayes(...; method=:rwmh, proposal=:mode)`).

Optimization runs in a prior-transformed unconstrained space by default
(log for positive supports, logit for bounded intervals, via
[`ParameterTransform`](@ref)), so bounded parameters never hit their
boundaries; the returned mode is in the natural parameter space. The
transform only reparameterizes the optimizer — the objective is the
natural-space log posterior, so the maximizer is the natural-space mode.

The Laplace approximation is
```math
\\log \\hat p(Y) = \\log L(\\theta^*) + \\log \\pi(\\theta^*)
    + \\tfrac{d}{2}\\log(2\\pi) - \\tfrac{1}{2}\\log\\det H,
```
where `H` is the Hessian of the negative log posterior at the mode `θ*` and
`d` the number of estimated parameters (Tierney & Kadane 1986). If `H` is not
finite and positive definite, `laplace_log_ml` is `NaN`, a warning is emitted,
and `inv_hessian` falls back to a diagonal matrix.

# Arguments
- `spec::_CompiledSpec{T}` — compiled model specification from `@model`
- `data::AbstractMatrix` — observed data in the package `T×n` convention (time in rows).
  Orientation is resolved by matching a dimension to `n_obs`; ambiguous or mismatched
  shapes throw an `ArgumentError` rather than being silently transposed.
- `θ0` — initial guess. Preferred: a `Dict{Symbol}`/`NamedTuple` keyed by parameter name
  (order-independent). A positional `AbstractVector` must be in **sorted prior-key order**
  and length-matched, else an informative `ArgumentError` is thrown.

# Keyword Arguments
- `priors::Dict{Symbol,<:Distribution}` — prior distributions keyed by parameter name
- `observables::Vector{Symbol}=Symbol[]` — observed endogenous variables (default: all)
- `measurement_error=nothing` — measurement error SDs
- `solver::Symbol=:gensys` — DSGE solver method
- `solver_kwargs::NamedTuple=NamedTuple()` — additional solver kwargs
- `trends::Union{Nothing,ObservationTrends}=nothing` — deterministic observation trends,
  so the mode is found under the same measurement equation the sampler uses
- `transform::Bool=true` — optimize in the unconstrained (prior-transformed) space
- `optimizer=:lbfgs` — optimizer symbol (`:lbfgs`, `:bfgs`, `:nelder_mead`)
- `f_reltol::Real=1e-8` — relative objective tolerance
- `max_iter::Int=500` — maximum optimizer iterations

# Returns
[`PosteriorMode`](@ref) carrying the mode, inverse Hessian, log posterior at
the mode, and the Laplace log marginal likelihood.

# References
- Tierney, L. & Kadane, J. B. (1986). Accurate Approximations for Posterior
  Moments and Marginal Densities. *JASA*, 81(393), 82-86.
- Roberts, G. O. & Rosenthal, J. S. (2001). Optimal Scaling for Various
  Metropolis-Hastings Algorithms. *Statistical Science*, 16(4), 351-367.
"""
function estimate_mode(spec::_CompiledSpec{T}, data::AbstractMatrix,
                       theta0::Union{AbstractVector{<:Real},AbstractDict{Symbol,<:Real},NamedTuple};
                       priors::Dict{Symbol,<:Distribution},
                       observables::Vector{Symbol}=Symbol[],
                       measurement_error=nothing,
                       solver::Symbol=:gensys,
                       solver_kwargs::NamedTuple=NamedTuple(),
                       trends::Union{Nothing,ObservationTrends{T}}=nothing,
                       transform::Bool=true,
                       optimizer=:lbfgs,
                       f_reltol::Real=default_abstol(T),
                       max_iter::Int=500) where {T<:AbstractFloat}
    return (Base.inferencebarrier(_estimate_mode_spec_impl))(
        spec, data, theta0, priors, observables, measurement_error,
        solver, solver_kwargs, trends, transform, optimizer, f_reltol, max_iter,
    )::PosteriorMode{T}
end

function Base.show(io::IO, pm::PosteriorMode{T}) where {T}
    d = length(pm.param_names)
    left_pairs = Pair{String,Any}[
        "Parameters" => d,
        "Converged"  => _yesno(pm.converged),
        "Iterations" => pm.n_iterations,
    ]
    if pm.is_mle
        right_pairs = Pair{String,Any}[
            "Log likelihood" => _fmt(pm.log_likelihood),
        ]
        header_title = "DSGE Maximum Likelihood"
        table_title = "Maximum Likelihood Estimates"
        est_col = "Estimate"
        sd_col = "Std (inverse Hessian)"
        banner = pm.converged ? nothing :
            "Warning: Maximum likelihood optimization did not converge after $(pm.n_iterations) iterations."
    else
        right_pairs = Pair{String,Any}[
            "Log posterior"  => _fmt(pm.log_posterior),
            "Log likelihood" => _fmt(pm.log_likelihood),
            "Laplace log-ML" => _fmt(pm.laplace_log_ml),
        ]
        header_title = "DSGE Posterior Mode (Laplace)"
        table_title = "Posterior Mode"
        est_col = "Mode"
        sd_col = "Std (Laplace)"
        banner = pm.converged ? nothing :
            "Warning: Posterior mode optimization did not converge after $(pm.n_iterations) iterations."
    end
    _estimation_header(io, header_title, left_pairs, right_pairs;
                       banner_warning=banner)

    sds = [(isfinite(pm.inv_hessian[i, i]) && pm.inv_hessian[i, i] > zero(T)) ?
           sqrt(pm.inv_hessian[i, i]) : T(NaN) for i in 1:d]
    mode_data = Matrix{Any}(undef, d, 3)
    for i in 1:d
        mode_data[i, 1] = string(pm.param_names[i])
        mode_data[i, 2] = _fmt(pm.mode[i])
        mode_data[i, 3] = _fmt(sds[i])
    end
    _pretty_table(io, mode_data;
        title=table_title,
        column_labels=["Parameter", est_col, sd_col],
        alignment=[:l, :r, :r])
end

# =============================================================================
# Internal: convert SMCState to BayesianDSGE
# =============================================================================

"""
    _smc_state_to_bayesian_dsge(state, prior, param_names, spec, method_sym,
                                  observables, measurement_error, solver, solver_kwargs)

Convert an `SMCState{T}` into a `BayesianDSGE{T}` result container.
"""
function _smc_state_to_bayesian_dsge(state::SMCState{T}, prior::DSGEPrior{T},
                                       param_names::Vector{Symbol},
                                       spec::_CompiledSpec{T}, method_sym::Symbol,
                                       observables::Vector{Symbol},
                                       measurement_error,
                                       solver::Symbol,
                                       solver_kwargs::NamedTuple,
                                       data::Matrix{T}=zeros(T, 0, 0),
                                       prefilter=nothing,
                                       trends=nothing;
                                       manifest=nothing) where {T<:AbstractFloat}
    # theta_draws: transpose from n_params × N_smc to N_smc × n_params
    theta_draws = Matrix{T}(state.theta_particles')

    # log_posterior = log_likelihoods + log_priors
    log_posterior = state.log_likelihoods .+ state.log_priors

    # Acceptance rate: last element of acceptance_rates, or 0
    acceptance_rate = isempty(state.acceptance_rates) ? zero(T) : last(state.acceptance_rates)

    # Build solution at posterior mean
    n_params = length(param_names)
    N = size(theta_draws, 1)

    # Compute weighted posterior mean
    w = exp.(state.log_weights .- _logsumexp(state.log_weights))
    theta_mean = zeros(T, n_params)
    for j in 1:N
        for i in 1:n_params
            theta_mean[i] += w[j] * theta_draws[j, i]
        end
    end

    sol, ss, solved_at = _build_solution_mean_or_hpd(spec, param_names, theta_mean,
                                                      theta_draws, log_posterior,
                                                      observables, measurement_error,
                                                      solver, solver_kwargs)

    BayesianDSGE{T}(
        theta_draws, log_posterior, param_names, prior,
        state.log_marginal_likelihood, method_sym, acceptance_rate,
        state.ess_history, state.phi_schedule,
        spec, sol, ss,
        state.n_lik_failures, state.n_lik_evals, solved_at,
        data, observables, measurement_error, solver, solver_kwargs,
        prefilter, trends; manifest=manifest
    )
end

# =============================================================================
# Internal: Geweke (1999) modified harmonic mean marginal-likelihood estimator
# =============================================================================

"""
    _geweke_mhm(draws, log_post_kernel; p=0.5) -> T

Geweke (1999) modified harmonic mean (MHM) estimator of the **log marginal
likelihood** from posterior draws — the Dynare-standard estimator for MCMC output.

Arguments
- `draws::AbstractMatrix{T}` — `S×d` matrix of post-burn-in posterior draws
  (rows = draws, columns = parameters). Relies on burn-in already being
  discarded (see [T023]).
- `log_post_kernel::AbstractVector{T}` — per-draw log posterior *kernel*
  `log L(θ⁽ˢ⁾) + log π(θ⁽ˢ⁾)` (log likelihood + log prior). Any additive
  constant in the likelihood cancels in the ratio and shifts the estimate by
  that same constant, so the estimate is on the **same additive scale as the
  SMC tempering-path estimator** (the Kalman log-likelihood carries its own
  normalizing constant in both paths) — `:mh` and `:smc` marginal likelihoods,
  and Bayes factors between them, are therefore comparable.

Method. With posterior sample mean `θ̄` and covariance `Σ`, the weighting
density `f` is a truncated multivariate normal on the `p`-probability ellipsoid
`{θ : (θ−θ̄)'Σ⁻¹(θ−θ̄) ≤ χ²_{d,p}}`, normalized by the truncation mass `τ = p`:

    log f(θ) = −log p − (d/2) log(2π) − ½ log|Σ| − ½ (θ−θ̄)'Σ⁻¹(θ−θ̄)   (inside)
             = −∞                                                        (outside)

and the estimator is

    log p̂(y) = log S − logsumexp_s( log f(θ⁽ˢ⁾) − log_post_kernel(θ⁽ˢ⁾) ).

Returns `NaN` (with a `@warn`) when the effective (finite-kernel) chain is too
short (`S < 10·d`) or when no draw falls inside the truncation region.

Reference: Geweke (1999), *Econometric Reviews* 18(1), 1–73.
"""
function _geweke_mhm(draws::AbstractMatrix{T}, log_post_kernel::AbstractVector{T};
                     p::Real=0.5) where {T<:AbstractFloat}
    d = size(draws, 2)
    finite = findall(isfinite, log_post_kernel)
    if length(finite) < 10 * d
        @warn "Geweke MHM: effective post-burn-in chain too short " *
              "(finite draws = $(length(finite)) < 10·d = $(10*d)); returning NaN. " *
              "Increase n_draws or reduce burnin for a usable marginal likelihood."
        return T(NaN)
    end
    D = Matrix{T}(draws[finite, :])
    L = Vector{T}(log_post_kernel[finite])
    S = length(finite)

    # Posterior mean and (unbiased) covariance of the sampled draws.
    θbar = vec(mean(D; dims=1))
    Σ = d == 1 ? reshape([var(vec(D))], 1, 1) : cov(D)
    Σsym = Symmetric(Matrix{T}(Σ))
    Σinv = Matrix{T}(robust_inv(Σsym; silent=true))
    logdetΣ = logdet_safe(Σsym)

    # Truncated-normal weighting density constants; τ = p is the truncation mass.
    thresh = T(quantile(Chisq(d), p))
    log_const = -log(T(p)) - T(d) / 2 * log(T(2π)) - logdetΣ / 2

    terms = fill(T(-Inf), S)
    n_inside = 0
    @inbounds for s in 1:S
        δ = @view(D[s, :]) .- θbar
        q = dot(δ, Σinv, δ)
        if q <= thresh
            terms[s] = (log_const - q / 2) - L[s]   # log f(θ) − log kernel(θ)
            n_inside += 1
        end
    end
    if n_inside == 0
        @warn "Geweke MHM: no draws fell inside the p=$(p) truncation region; " *
              "returning NaN (degenerate or extremely diffuse posterior sample)."
        return T(NaN)
    end
    return log(T(S)) - _logsumexp(terms)
end

# =============================================================================
# Internal: convert MH output to BayesianDSGE
# =============================================================================

"""
    _mh_to_bayesian_dsge(draws, log_posterior, acceptance_rate,
                           prior, param_names, spec,
                           observables, measurement_error, solver, solver_kwargs)

Convert MH sampler output into a `BayesianDSGE{T}` result container.
"""
function _mh_to_bayesian_dsge(draws::Matrix{T}, log_posterior::Vector{T},
                                acceptance_rate::T,
                                prior::DSGEPrior{T},
                                param_names::Vector{Symbol},
                                spec::_CompiledSpec{T},
                                observables::Vector{Symbol},
                                measurement_error,
                                solver::Symbol,
                                solver_kwargs::NamedTuple,
                                n_failed::Int=0,
                                n_evals::Int=0,
                                data::Matrix{T}=zeros(T, 0, 0),
                                prefilter=nothing,
                                trends=nothing;
                                n_chains::Int=1,
                                manifest=nothing,
                                post_draws::Matrix{T}=draws,
                                post_log_posterior::Vector{T}=log_posterior) where {T<:AbstractFloat}
    # Posterior mean from post-burn-in draws (excludes warmup when keep_burnin=true; A17)
    theta_mean = vec(mean(post_draws; dims=1))

    sol, ss, solved_at = _build_solution_mean_or_hpd(spec, param_names, theta_mean,
                                                      post_draws, post_log_posterior,
                                                      observables, measurement_error,
                                                      solver, solver_kwargs)

    # Log marginal likelihood via Geweke (1999) modified harmonic mean (E-04 / #130, A17).
    # `post_log_posterior` stores post-burn-in kernel log L(θ) + log π(θ), on the same
    # additive scale as the SMC tempering-path estimator, so :mh and :smc marginal
    # likelihoods (and Bayes factors between them) are comparable. Returns NaN + @warn
    # when the post-burn-in chain is too short.
    log_ml = _geweke_mhm(post_draws, post_log_posterior)

    BayesianDSGE{T}(
        draws, log_posterior, param_names, prior,
        log_ml, :rwmh, acceptance_rate,
        T[], T[],  # no ESS history or phi schedule for MH
        spec, sol, ss,
        n_failed, n_evals, solved_at,
        data, observables, measurement_error, solver, solver_kwargs,
        prefilter, trends; n_chains=n_chains, manifest=manifest
    )
end

# =============================================================================
# Internal: build solution and state space at a given parameter vector
# =============================================================================

"""
    _build_solution_at_theta(spec, param_names, theta, observables,
                               measurement_error, solver, solver_kwargs)

Build the DSGE solution and state space at a given parameter vector.
Returns `(solution, state_space)`.
"""
function _build_solution_at_theta(spec::_CompiledSpec{T}, param_names::Vector{Symbol},
                                    theta::Vector{T},
                                    observables::Vector{Symbol},
                                    measurement_error,
                                    solver::Symbol,
                                    solver_kwargs::NamedTuple;
                                    build_observation::Bool=true) where {T<:AbstractFloat}
    if _spec_has_household(spec)
        new_spec = _update_ha_params(spec, param_names, theta)
        ha_m = solver === :gensys ? :ssj : solver
        sol = solve(new_spec; method=ha_m, solver_kwargs...)
        build_observation || return (sol, nothing)
        ss = _build_ha_state_space(sol, observables, measurement_error)
        return sol, ss
    end
    # Update spec parameters
    new_pv = copy(spec.param_values)
    for (i, pn) in enumerate(param_names)
        new_pv[pn] = theta[i]
    end

    new_spec = _respec(spec, new_pv)

    new_spec = compute_steady_state(new_spec)
    sol = _with_silent_determinacy() do
        solve(new_spec; method=solver, solver_kwargs...)
    end

    # Posterior-draw rebuilds for irf/fevd/simulate only need the solution —
    # skip the observation equation (it throws on stochastic singularity when
    # all endogenous variables are treated as observables with no measurement error)
    build_observation || return (sol, nothing)

    # Build observation equation and state space
    Z, d, H = _build_observation_equation(new_spec, observables, measurement_error)
    d = _effective_obs_offset(d, new_spec, sol, observables)

    # Dispatch on solution type for state space construction
    if sol isa PerturbationSolution
        ss = _build_nonlinear_state_space(sol, Z, d, H)
    elseif sol isa ProjectionSolution
        # ProjectionStateSpace particles already carry steady_state in levels; retain only extra intercept (A13)
        d_proj = Vector{T}(d) .- Z * sol.steady_state
        ss = _build_projection_state_space(sol, Z, d_proj, H)
    else
        ss = _build_state_space(sol, Z, d, H)
    end

    return sol, ss
end

"""
    _try_build_solution(spec, param_names, theta, observables, measurement_error,
                         solver, solver_kwargs) -> Union{Nothing, Tuple}

Build the solution/state space at `theta`, returning `nothing` on a narrow DSGE-solve
failure — a benign per-θ numeric error (`_benign_solve_error`) OR a returned-but-
indeterminate linear solution (an indeterminate model does NOT throw; `solve` returns
a `DSGESolution` with `is_determined == false`). Non-benign exceptions propagate.
"""
function _try_build_solution(spec::_CompiledSpec{T}, param_names::Vector{Symbol},
                              theta::Vector{T}, observables::Vector{Symbol},
                              measurement_error, solver::Symbol,
                              solver_kwargs::NamedTuple) where {T<:AbstractFloat}
    local sol, ss
    try
        sol, ss = _build_solution_at_theta(spec, param_names, theta,
                                            observables, measurement_error,
                                            solver, solver_kwargs)
    catch err
        _benign_solve_error(err) && return nothing
        rethrow(err)
    end
    if sol isa DSGESolution && !is_determined(sol)
        return nothing
    end
    return (sol, ss)
end

"""
    _build_solution_mean_or_hpd(spec, param_names, theta_mean, theta_draws,
                                 log_posterior, observables, measurement_error,
                                 solver, solver_kwargs) -> (sol, ss, solved_at)

Build the result-container solution at the posterior mean; if the mean is
indeterminate / fails to solve (common for multimodal or boundary posteriors), fall
back to the **highest-posterior draw** — the whole estimation no longer errors after
sampling succeeded. Returns the solution, state space, and a `solved_at` marker
(`:posterior_mean` or `:highest_posterior_draw`).
"""
function _build_solution_mean_or_hpd(spec::_CompiledSpec{T}, param_names::Vector{Symbol},
                                      theta_mean::Vector{T}, theta_draws::Matrix{T},
                                      log_posterior::Vector{T}, observables::Vector{Symbol},
                                      measurement_error, solver::Symbol,
                                      solver_kwargs::NamedTuple) where {T<:AbstractFloat}
    result = _try_build_solution(spec, param_names, theta_mean, observables,
                                  measurement_error, solver, solver_kwargs)
    if result !== nothing
        sol, ss = result
        return sol, ss, :posterior_mean
    end
    idx = argmax(log_posterior)
    theta_hpd = Vector{T}(@view theta_draws[idx, :])
    @warn "Posterior-mean solve failed/indeterminate; building the result container at " *
          "the highest-posterior draw (index $idx). IRFs/FEVDs reflect that draw, not the " *
          "posterior mean — see result.solved_at."
    sol, ss = _build_solution_at_theta(spec, param_names, theta_hpd, observables,
                                        measurement_error, solver, solver_kwargs)
    return sol, ss, :highest_posterior_draw
end

# =============================================================================
# Posterior analysis functions
# =============================================================================

"""
    posterior_summary(result::BayesianDSGE{T}; min_ess::Real=400, conf_level::Real=DEFAULT_CI_MACRO) → Dict{Symbol, Dict{Symbol, T}}

Compute posterior summary statistics for each estimated parameter.

Returns a dictionary keyed by parameter name, each containing:
- `:mean` — posterior mean
- `:median` — posterior median (50th percentile)
- `:std` — posterior standard deviation
- `:ci_lower` — lower quantile of the `conf_level` credible interval (16th percentile by default for 68%)
- `:ci_upper` — upper quantile of the `conf_level` credible interval (84th percentile by default for 68%)

For RWMH chains (`method == :rwmh`), each entry additionally carries
- `:ess_bulk` — rank-normalized bulk effective sample size (Vehtari et al. 2021)
- `:low_ess` — `1.0` when `ess_bulk < min_ess` (default 400, the Vehtari et al.
  recommendation), else `0.0`

and a warning names the offending parameters — credible intervals from a chain
with low ESS are not reliable. Pass a smaller `min_ess` to relax the check.
"""
function posterior_summary(result::BayesianDSGE{T};
                           min_ess::Real=400,
                           conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    q_lo, q_med, q_hi = _conf_level_to_quantiles(lv)
    n_params = length(result.param_names)
    summary = Dict{Symbol, Dict{Symbol, T}}()

    for i in 1:n_params
        pn = result.param_names[i]
        draws_i = result.theta_draws[:, i]

        # Interpolated quantiles via Statistics.quantile rather than ad-hoc order-statistic
        # indexing (E-20 / #144). The stored draws are unweighted after the SMC terminal
        # resample (E-09 / #132), so a plain quantile is correct.
        summary[pn] = Dict{Symbol, T}(
            :mean => mean(draws_i),
            :median => quantile(draws_i, q_med),
            :std => std(draws_i),
            :ci_lower => quantile(draws_i, q_lo),
            :ci_upper => quantile(draws_i, q_hi)
        )
    end

    # ESS reliability check — MCMC chains only (SMC draws are weighted particle
    # systems where autocorrelation-based ESS does not apply)
    if result.method in (:rwmh, :hmc, :nuts)
        low = Symbol[]
        for i in 1:n_params
            pn = result.param_names[i]
            ess_i = _ess_bulk(result.theta_draws[:, i]; n_chains=result.n_chains)
            summary[pn][:ess_bulk] = ess_i
            is_low = isfinite(ess_i) && ess_i < min_ess
            summary[pn][:low_ess] = is_low ? one(T) : zero(T)
            is_low && push!(low, pn)
        end
        if !isempty(low)
            @warn "posterior_summary: bulk ESS below $min_ess for " *
                  join(string.(low), ", ") *
                  " — credible intervals may be unreliable; run a longer chain, " *
                  "seed the proposal via proposal=:mode, or use method=:smc"
        end
    end

    return summary
end

"""
    marginal_likelihood(result::BayesianDSGE{T}; method=:stored, proposal=:normal,
                        df=5, n_proposal=0, max_iter=1000, tol=1e-10,
                        threaded=true, rng=Random.default_rng(), seed=nothing) -> T

Return the log marginal likelihood (model evidence) from Bayesian DSGE estimation.

When `method === :stored` (default), returns the stored log marginal likelihood:
for SMC methods this is the normalizing-constant estimate from the adaptive
tempering schedule, and for RWMH (`:rwmh`) it is the Geweke (1999) modified
harmonic mean (MHM) estimate on the same additive scale.

When `method === :bridge`, computes the Meng & Wong (1996) / Gronau et al. (2017)
bridge sampling estimate from stored posterior draws in prior-transformed
unconstrained space (`proposal` in `(:normal, :t)`).

# Arguments
- `result::BayesianDSGE{T}`: Bayesian DSGE estimation result.

# Keyword Arguments
- `method::Symbol=:stored`: estimator (`:stored` or `:bridge`).
- `proposal::Symbol=:normal`: bridge-sampling proposal family (`:normal` or `:t`).
- `df::Real=5`: degrees of freedom when `proposal === :t`.
- `n_proposal::Int=0`: number of proposal draws for bridge sampling (`0` matches posterior draw count).
- `max_iter::Int=1000`: maximum fixed-point iterations for bridge sampling.
- `tol::Real=1e-10`: relative convergence tolerance for bridge-sampling iteration.
- `threaded::Bool=true`: parallelize likelihood evaluations across threads during bridge sampling.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for proposal draws.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `T`: estimated log marginal likelihood ``\\log \\hat{p}(Y)``.

# References
- Geweke, J. (1999). Using simulation methods for Bayesian econometric models.
  *Econometric Reviews*, 18(1), 1-73.
- Meng, X.-L. & Wong, W. H. (1996). Simulating Ratios of Normalizing Constants
  via a Simple Identity. *Statistica Sinica*, 6, 831-860.
- Gronau, Q. F. et al. (2017). A Tutorial on Bridge Sampling.
  *Journal of Mathematical Psychology*, 81, 80-97.
"""
function marginal_likelihood(result::BayesianDSGE{T};
                             method::Symbol=:stored,
                             proposal::Symbol=:normal,
                             df::Real=5,
                             n_proposal::Int=0,
                             max_iter::Int=1000,
                             tol::Real=1e-10,
                             threaded::Bool=true,
                             rng::AbstractRNG=Random.default_rng(),
                             seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    if method === :stored
        return result.log_marginal_likelihood
    elseif method === :bridge
        return _bridge_sampling_ml(result; proposal=proposal, df=df,
                                   n_proposal=n_proposal, max_iter=max_iter,
                                   tol=tol, threaded=threaded, rng=rng, seed=seed)
    else
        throw(ArgumentError("marginal_likelihood: method must be :stored or :bridge, got :$method"))
    end
end

"""
    bayes_factor(r1::BayesianDSGE, r2::BayesianDSGE) → T

Compute the log Bayes factor comparing model 1 to model 2:
`log BF₁₂ = log p(Y|M₁) - log p(Y|M₂)`.

A positive value favors model 1; negative favors model 2.
Following Kass & Raftery (1995), `2 * log BF > 6` is strong evidence.

Both marginal likelihoods must be on the same additive scale: SMC (tempering
path) and `:rwmh` (Geweke MHM) estimates are comparable by construction, but
compare estimators consistently and prefer SMC when available.

# References
- Kass, R. E. & Raftery, A. E. (1995). Bayes Factors.
  *Journal of the American Statistical Association*, 90(430), 773-795.
"""
function bayes_factor(r1::BayesianDSGE, r2::BayesianDSGE)
    return r1.log_marginal_likelihood - r2.log_marginal_likelihood
end

# Internal bridge sampling implementation (invoked via `marginal_likelihood(res; method=:bridge)`).
function _bridge_sampling_ml(result::BayesianDSGE{T};
                             proposal::Symbol=:normal,
                             df::Real=5,
                             n_proposal::Int=0,
                             max_iter::Int=1000,
                             tol::Real=1e-10,
                             threaded::Bool=true,
                             rng::AbstractRNG=Random.default_rng(),
                             seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    proposal in (:normal, :t) ||
        throw(ArgumentError("proposal must be :normal or :t, got :$proposal"))
    # Guard #1065: never silently evaluate a mismatched linear Kalman filter on :smc2 posteriors
    if result.method === :smc2
        throw(ArgumentError(
            "marginal_likelihood(method=:bridge) is not supported for :smc2 posteriors because " *
            "bridge sampling requires exact deterministic log-likelihood evaluations (stochastic " *
            "particle-filter estimates bias the bridge ratio, and linear Kalman would evaluate a " *
            "mismatched model). Use `marginal_likelihood(result)` (i.e. `method=:stored`), which " *
            "returns the SMC² tempering-path log marginal likelihood " *
            "($(result.log_marginal_likelihood))."))
    end
    N, d = size(result.theta_draws)

    if isempty(result.data)
        @warn "marginal_likelihood(method=:bridge): result carries no estimation data " *
              "(hand-constructed result?); returning NaN"
        return T(NaN)
    end
    if N < max(20, 4 * d)
        @warn "marginal_likelihood(method=:bridge): chain too short (N=$N draws for d=$d " *
              "parameters); returning NaN"
        return T(NaN)
    end

    prior = result.priors
    pt = ParameterTransform(prior.lower, prior.upper)

    # Transform all draws to the unconstrained space; drop boundary or non-finite rows
    phi = fill(T(NaN), N, d)
    for i in 1:N
        try
            phi[i, :] = to_unconstrained(pt, result.theta_draws[i, :])
        catch e
            (e isa ArgumentError || e isa DomainError) || rethrow(e)
        end
    end
    finite_rows = [all(isfinite, @view phi[i, :]) for i in 1:N]
    log_post = result.log_posterior
    if !all(finite_rows)
        keep = findall(finite_rows)
        length(keep) < max(20, 4 * d) &&
            (@warn "marginal_likelihood(method=:bridge): too few interior draws after transform"; return T(NaN))
        phi = phi[keep, :]
        log_post = result.log_posterior[keep]
        N = length(keep)
    end

    # First half fits the proposal, second half enters the bridge (Gronau et al.)
    n_fit = N ÷ 2
    idx_bridge = (n_fit+1):N
    n1 = length(idx_bridge)
    n2 = n_proposal > 0 ? n_proposal : n1

    mu_g = vec(mean(@view(phi[1:n_fit, :]); dims=1))
    Sigma_g = cov(@view(phi[1:n_fit, :]))
    Sigma_g = Matrix{T}((Sigma_g + Sigma_g') / 2)
    L = _suppress_warnings() do
        safe_cholesky(Sigma_g)
    end
    Sigma_pd = Matrix{T}(L * L')
    g = proposal == :normal ? MvNormal(mu_g, Sigma_pd) :
                              MvTDist(T(df), mu_g, Sigma_pd)

    # log |J(φ)| — Jacobian of the unconstrained → constrained map (shared,
    # numerically stable implementation)
    log_jac(phiv) = log_jacobian(pt, phiv)

    # ℓ₁: posterior-kernel over proposal at the bridge half (kernel values stored)
    l1 = zeros(T, n1)
    for (k, i) in enumerate(idx_bridge)
        phiv = phi[i, :]
        l1[k] = log_post[i] + log_jac(phiv) - T(logpdf(g, phiv))
    end

    # ℓ₂: posterior-kernel over proposal at fresh g draws — evaluated through the
    # same likelihood closure the samplers used (preserving trends and HA/Economy dispatch)
    ll_fn = if result.spec isa _CompiledSpec && _spec_has_household(result.spec)
        _build_ha_likelihood_fn(result.spec, result.param_names, result.data,
                                result.observables, result.measurement_error,
                                result.solver, result.solver_kwargs)
    elseif result.spec isa _CompiledSpec
        res_filter = result.manifest !== nothing ?
                     Symbol(get(result.manifest.settings, "filter", "auto")) : :auto
        if res_filter in (:inversion, :qkf, :ckf)
            _build_nonlinear_likelihood_fn(result.spec, result.param_names, result.data,
                                           result.observables, result.measurement_error,
                                           result.solver, result.solver_kwargs, res_filter;
                                           trends=result.trends)
        else
            _build_likelihood_fn(result.spec, result.param_names, result.data,
                                 result.observables, result.measurement_error,
                                 result.solver, result.solver_kwargs;
                                 trends=result.trends)
        end
    else
        _bridge_likelihood_for_model(result)
    end
    phi_g = rand(rng, g, n2)                       # d × n2
    l2 = fill(T(-Inf), n2)
    function _eval_bridge_j!(j::Int)
        phiv = Vector{T}(phi_g[:, j])
        theta_j = to_constrained(pt, phiv)
        lp = _log_prior(theta_j, prior)
        isfinite(lp) || return nothing
        ll = ll_fn(theta_j)
        isfinite(ll) || return nothing
        l2[j] = ll + lp + log_jac(phiv) - T(logpdf(g, phiv))
        return nothing
    end
    _parallel_for(_eval_bridge_j!, n2; threaded=threaded)
    n2_finite = count(isfinite, l2)
    if n2_finite < max(10, n2 ÷ 20)
        @warn "marginal_likelihood(method=:bridge): only $n2_finite of $n2 proposal draws yield a " *
              "finite posterior kernel; proposal too diffuse — returning NaN"
        return T(NaN)
    end

    # Bridge recursion in shifted log space
    lstar = median(filter(isfinite, l1))
    e1 = [isfinite(v) ? exp(v - lstar) : zero(T) for v in l1]
    e2 = [isfinite(v) ? exp(v - lstar) : zero(T) for v in l2]
    s1 = T(n1) / (n1 + n2)
    s2 = T(n2) / (n1 + n2)

    r = one(T)
    converged = false
    for _ in 1:max_iter
        num = mean(e2 ./ (s1 .* e2 .+ s2 * r))
        den = mean(one(T) ./ (s1 .* e1 .+ s2 * r))
        r_new = num / den
        if !isfinite(r_new) || r_new <= 0
            break
        end
        if abs(r_new - r) <= tol * abs(r_new)
            r = r_new
            converged = true
            break
        end
        r = r_new
    end

    if !converged || !isfinite(r) || r <= 0
        @warn "marginal_likelihood(method=:bridge): bridge recursion did not converge in " *
              "$max_iter iterations; returning NaN"
        return T(NaN)
    end

    return log(r) + lstar
end

"""
    prior_posterior_table(result::BayesianDSGE{T}; min_ess=400,
                          conf_level=DEFAULT_CI_MACRO) -> Vector{NamedTuple}

Generate rows for a prior-posterior comparison table.

# Arguments
- `result::BayesianDSGE{T}`: Bayesian DSGE estimation result.

# Keyword Arguments
- `min_ess::Real=400`: minimum bulk effective sample size threshold below which `low_ess` is flagged (RWMH chains only).
- `conf_level::Real=DEFAULT_CI_MACRO`: credible interval coverage probability (default `0.68`, corresponding to the 16th and 84th percentiles).

# Returns
- `Vector{NamedTuple}`: one row per parameter containing:
  - `param` — parameter name
  - `prior_dist` — prior distribution type
  - `prior_mean` — prior mean
  - `prior_std` — prior standard deviation
  - `post_mean` — posterior mean
  - `post_std` — posterior standard deviation
  - `ci_lower` — posterior lower credible quantile
  - `ci_upper` — posterior upper credible quantile
  - `low_ess` — `true` when the parameter's bulk ESS falls below `min_ess` (RWMH chains only; always `false` for SMC results)
"""
function prior_posterior_table(result::BayesianDSGE{T};
                               min_ess::Real=400,
                               conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    ps = posterior_summary(result; min_ess=min_ess, conf_level=conf_level)
    n_params = length(result.param_names)

    rows = NamedTuple[]
    for i in 1:n_params
        pn = result.param_names[i]
        d = result.priors.distributions[i]
        row = (
            param = pn,
            prior_dist = string(typeof(d).name.name),
            prior_mean = T(mean(d)),
            prior_std = T(std(d)),
            post_mean = ps[pn][:mean],
            post_std = ps[pn][:std],
            ci_lower = ps[pn][:ci_lower],
            ci_upper = ps[pn][:ci_upper],
            low_ess = get(ps[pn], :low_ess, zero(T)) == one(T)
        )
        push!(rows, row)
    end

    return rows
end

"""
    posterior_predictive(result::BayesianDSGE{T}, n_sim::Int;
                          n_periods::Int=100,
                          rng::AbstractRNG=Random.default_rng()) → Array{T,3}

Simulate from the posterior predictive distribution.

For `n_sim` randomly selected posterior draws, solves the model at those
parameter values and simulates forward `n_periods` periods.

# Arguments
- `result` — Bayesian estimation result
- `n_sim` — number of simulated paths

# Keyword Arguments
- `n_periods::Int=100` — number of periods per simulation
- `threaded::Bool=true` — evaluate posterior predictive draws across threads with thread-count-invariant per-draw RNG streams
- `seed::Union{Nothing,Integer}=nothing` — owns the RNG when given (`seed` wins over `rng`)
- `rng::AbstractRNG=Random.default_rng()` — random number generator

# Returns
`n_sim × n_periods × n_vars` array of simulated paths.
"""
function posterior_predictive(result::BayesianDSGE{T}, n_sim::Int;
                               n_periods::Int=100,
                               threaded::Bool=true,
                               seed::Union{Nothing,Integer}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n_draws_total = size(result.theta_draws, 1)
    spec = result.spec

    # Determine number of variables from spec
    n_vars = spec.augmented ? length(spec.original_endog) : spec.n_endog

    # Pre-draw indices and per-draw seeds sequentially so threaded=false == threaded=true and 1T == NT (#948)
    draw_indices = Int[rand(rng, 1:n_draws_total) for _ in 1:n_sim]
    sim_seeds = rand(rng, UInt64, n_sim)
    slots = Vector{Union{Nothing,Matrix{T}}}(nothing, n_sim)

    function _run_pp_draw!(s::Int)
        local_rng = Random.Xoshiro(sim_seeds[s])
        theta = result.theta_draws[draw_indices[s], :]
        new_pv = copy(spec.param_values)
        for (i, pn) in enumerate(result.param_names)
            new_pv[pn] = theta[i]
        end
        new_spec = _respec(spec, new_pv)
        try
            new_spec = compute_steady_state(new_spec)
            sol = solve(new_spec; method=:gensys, silent=true)
            if is_determined(sol)
                sim = simulate(sol, n_periods; rng=local_rng)  # n_periods × n_vars
                slots[s] = Matrix{T}(sim)
            end
        catch e
            _benign_solve_error(e) || rethrow(e)
        end
        return nothing
    end

    _parallel_for(_run_pp_draw!, n_sim; threaded=threaded)

    paths_list = Matrix{T}[p for p in slots if p !== nothing]
    n_valid = length(paths_list)
    n_dropped = n_sim - n_valid
    n_dropped > 0 && @warn "posterior_predictive: dropped $(n_dropped)/$(n_sim) draws " *
        "($(round(100*n_dropped/n_sim; digits=1))%) that failed to solve."

    # Stack into (n_valid × n_periods × n_vars); first dim is successful draws only.
    paths = Array{T,3}(undef, n_valid, n_periods, n_vars)
    for s in 1:n_valid
        paths[s, :, :] = paths_list[s]
    end

    return paths
end

# =============================================================================
# Prior predictive & posterior predictive checks (Gelman, Meng & Stern 1996)
# =============================================================================

"""
    PriorPredictiveResult{T}

Prior predictive distribution of summary statistics.

# Fields
- `stat_names::Vector{String}` — statistic labels
- `stats::Matrix{T}` — `n_effective × n_stats` draw-level statistics
- `n_draws::Int` — requested prior draws
- `n_effective::Int` — draws that solved and simulated successfully
- `T_periods::Int` — simulated sample length per draw
"""
struct PriorPredictiveResult{T<:AbstractFloat}
    stat_names::Vector{String}
    stats::Matrix{T}
    n_draws::Int
    n_effective::Int
    T_periods::Int
end

"""
    PosteriorPredictiveCheck{T}

Posterior predictive check result.

# Fields
- `stat_names::Vector{String}` — statistic labels
- `observed::Vector{T}` — statistics computed on the observed data
- `replicated::Matrix{T}` — `n_effective × n_stats` statistics on replicated datasets
- `p_values::Vector{T}` — posterior predictive p-values `P(T(y_rep) ≥ T(y_obs))`
- `n_draws::Int` — requested posterior draws
- `n_effective::Int` — draws that solved and simulated successfully
"""
struct PosteriorPredictiveCheck{T<:AbstractFloat}
    stat_names::Vector{String}
    observed::Vector{T}
    replicated::Matrix{T}
    p_values::Vector{T}
    n_draws::Int
    n_effective::Int
end

"""
    _make_default_stats(observables) → Function

Default predictive summary statistics: mean, variance, and first-order
autocorrelation of each observable, plus pairwise cross-correlations.
"""
function _make_default_stats(observables::Vector{Symbol})
    return function (Y::AbstractMatrix)
        names = String[]
        vals = Float64[]
        n = length(observables)
        for (j, o) in enumerate(observables)
            yj = @view Y[:, j]
            push!(names, "mean_$o");
            push!(vals, mean(yj))
            push!(names, "var_$o")
            push!(vals, var(yj))
            v = var(yj)
            r1 = v > 0 ? cor(@view(Y[2:end, j]), @view(Y[1:end-1, j])) : 0.0
            push!(names, "ar1_$o")
            push!(vals, r1)
        end
        for i in 1:n, j in (i+1):n
            push!(names, "corr_$(observables[i])_$(observables[j])")
            push!(vals, cor(@view(Y[:, i]), @view(Y[:, j])))
        end
        return (names, vals)
    end
end

"""
    _stat_pairs(out) → (names::Vector{String}, values::Vector{Float64})

Normalize a stats-function return value: accepts a `(names, values)` tuple or a
`NamedTuple` of scalars.
"""
_stat_pairs(out::Tuple{<:AbstractVector,<:AbstractVector}) =
    (String.(out[1]), Float64.(out[2]))
_stat_pairs(out::NamedTuple) = (String.(collect(keys(out))), Float64.(collect(values(out))))

"""
    _predictive_stats_loop(spec, thetas, param_names, observables, T_periods,
                           stats_fn, solver, solver_kwargs, rng)
        → (stat_names, stats_matrix, n_effective)

Shared loop for predictive simulation: for each parameter draw (row of
`thetas`), solve the model, simulate `T_periods`, restrict to the observables,
and compute the summary statistics. Failed solves/simulations are **dropped and
counted**, never zero-filled.
"""
function _predictive_stats_loop(spec::_CompiledSpec{T}, thetas::AbstractMatrix{T},
                                param_names::Vector{Symbol},
                                observables::Vector{Symbol}, T_periods::Int,
                                stats_fn, solver::Symbol,
                                solver_kwargs::NamedTuple,
                                rng::AbstractRNG;
                                threaded::Bool=true) where {T<:AbstractFloat}
    var_syms = spec.augmented ? spec.original_endog : spec.endog
    obs_idx = [findfirst(==(o), var_syms) for o in observables]
    any(isnothing, obs_idx) &&
        throw(ArgumentError("observables must be endogenous variables of the spec"))
    obs_idx = Vector{Int}(obs_idx)

    n = size(thetas, 1)
    sim_seeds = rand(rng, UInt64, n)
    slot_names = Vector{Union{Nothing,Vector{String}}}(nothing, n)
    slot_vals = Vector{Union{Nothing,Vector{Float64}}}(nothing, n)
    slot_errs = Vector{Any}(nothing, n)

    eff_solver_kwargs = if solver in (:projection, :pfi) && threaded && Threads.nthreads() > 1
        merge(solver_kwargs, (threaded=false,))
    else
        solver_kwargs
    end

    function _run_pred_stat!(s::Int)
        local_rng = Random.Xoshiro(sim_seeds[s])
        theta = Vector{T}(thetas[s, :])
        try
            new_pv = copy(spec.param_values)
            for (i, pn) in enumerate(param_names)
                new_pv[pn] = theta[i]
            end
            new_spec = _respec(spec, new_pv)
            new_spec = compute_steady_state(new_spec)
            sol = _with_silent_determinacy() do
                solve(new_spec; method=solver, eff_solver_kwargs...)
            end
            if sol isa DSGESolution && !is_determined(sol)
                return nothing
            end
            sim = simulate(sol, T_periods; rng=local_rng)      # T_periods × n_vars
            Y = sim[:, obs_idx]
            all(isfinite, Y) || return nothing
            names, vals = _stat_pairs(stats_fn(Y))
            slot_names[s] = names
            slot_vals[s] = vals
        catch e
            (_is_recoverable_draw_error(e) || e isa ArgumentError) || rethrow(e)
            slot_errs[s] = e
        end
        return nothing
    end

    _parallel_for(_run_pred_stat!, n; threaded=threaded)

    stat_names = String[]
    rows = Vector{Vector{Float64}}()
    last_err = nothing
    for s in 1:n
        if slot_vals[s] !== nothing
            if isempty(stat_names)
                append!(stat_names, slot_names[s])
            end
            length(slot_vals[s]) == length(stat_names) && push!(rows, slot_vals[s])
        elseif slot_errs[s] !== nothing
            last_err = slot_errs[s]
        end
    end

    n_eff = length(rows)
    n_eff == 0 && throw(ArgumentError(
        "0/$(n) prior-predictive draws succeeded; last error: " *
        (last_err === nothing ? "(none captured)" : sprint(showerror, last_err))))
    stats_mat = Matrix{T}(reduce(vcat, (permutedims(r) for r in rows)))
    return stat_names, stats_mat, n_eff
end

"""
    prior_predictive(spec, priors; n_draws=500, n_periods=200,
                     observables=Symbol[], stats=nothing, solver=:gensys,
                     solver_kwargs=NamedTuple(), rng=Random.default_rng())
        → PriorPredictiveResult

Prior predictive analysis (Geweke 2005): draw parameters from the prior, solve
the model, simulate `n_periods` of observables, and record summary statistics
per draw — the implied *prior predictive distribution* of the statistics. Use
this to check whether a prior implies economically absurd data **before**
estimating.

Draws where the model fails to solve are dropped and counted (`n_effective`);
a warning reports the skipped fraction when it exceeds 10%.

# Keyword Arguments
- `n_draws::Int=500` — prior draws
- `n_periods::Int=200` — simulated periods per draw
- `observables::Vector{Symbol}=Symbol[]` — observables (default: all endogenous)
- `stats=nothing` — statistic function `Y::Matrix → (names, values)` or
  `NamedTuple`; default: mean/variance/AR(1) per observable + cross-correlations
- `solver::Symbol=:gensys`, `solver_kwargs::NamedTuple=NamedTuple()` — solver method and keyword arguments
- `threaded::Bool=true` — evaluate prior draws across threads with thread-count-invariant per-draw RNG streams
- `seed::Union{Nothing,Integer}=nothing` — owns the RNG when given (`seed` wins over `rng`)
- `rng::AbstractRNG=Random.default_rng()` — random number generator
"""
function prior_predictive(spec::_CompiledSpec{T},
                          priors::Dict{Symbol,<:Distribution};
                          n_draws::Int=500,
                          n_periods::Int=200,
                          observables::Vector{Symbol}=Symbol[],
                          stats=nothing,
                          solver::Symbol=:gensys,
                          solver_kwargs::NamedTuple=NamedTuple(),
                          threaded::Bool=true,
                          seed::Union{Nothing,Integer}=nothing,
                          rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _require_estimable_spec(:prior_predictive, spec)
    prior = _build_bayes_prior(priors)
    param_names = prior.param_names
    d = length(param_names)
    if isempty(observables)
        observables = spec.augmented ? copy(spec.original_endog) : copy(spec.endog)
    end
    stats_fn = stats === nothing ? _make_default_stats(observables) : stats

    thetas = zeros(T, n_draws, d)
    for s in 1:n_draws, i in 1:d
        for attempt in 1:100
            draw = T(rand(rng, prior.distributions[i]))
            if prior.lower[i] <= draw <= prior.upper[i]
                thetas[s, i] = draw
                break
            end
            if attempt == 100
                lo = isfinite(prior.lower[i]) ? prior.lower[i] : T(0)
                hi = isfinite(prior.upper[i]) ? prior.upper[i] : T(1)
                thetas[s, i] = (lo + hi) / 2
            end
        end
    end

    stat_names, stats_mat, n_eff = _predictive_stats_loop(
        spec, thetas, param_names, observables, n_periods, stats_fn,
        solver, solver_kwargs, rng; threaded=threaded)

    skipped = n_draws - n_eff
    if skipped > n_draws ÷ 10
        @warn "prior_predictive: $skipped of $n_draws prior draws failed to solve " *
              "(indeterminate/explosive) and were dropped — the prior puts substantial " *
              "mass outside the determinacy region"
    end
    n_eff == 0 && @warn "prior_predictive: no prior draw produced a valid simulation"

    return PriorPredictiveResult{T}(stat_names, stats_mat, n_draws, n_eff, n_periods)
end

"""
    posterior_predictive_check(result::BayesianDSGE; data=nothing, n_draws=200,
                               stats=nothing, rng=Random.default_rng())
        → PosteriorPredictiveCheck

Posterior predictive checks (Gelman, Meng & Stern 1996): draw parameter vectors
from the posterior, simulate replicated datasets of the observed sample length,
compute summary statistics on each replication and on the observed data, and
report the **posterior predictive p-value** per statistic,

```math
p_j = \\Pr\\big(T_j(y^{\\mathrm{rep}}) \\geq T_j(y^{\\mathrm{obs}})\\big).
```

Interior p-values (say 0.05–0.95) indicate the model reproduces that feature of
the data; extreme p-values flag misspecification along that dimension. Failed
draws are dropped and counted (`n_effective`), never zero-filled.

# Keyword Arguments
- `data::Union{Nothing,AbstractMatrix}=nothing` — observed data; default: the sample stored on the result
- `n_draws::Int=200` — posterior draws to replicate
- `stats=nothing` — statistic function (same contract as [`prior_predictive`](@ref))
- `threaded::Bool=true` — evaluate replicated posterior draws across threads with thread-count-invariant per-draw RNG streams
- `seed::Union{Nothing,Integer}=nothing` — owns the RNG when given (`seed` wins over `rng`)
- `rng::AbstractRNG=Random.default_rng()` — random number generator
"""
function posterior_predictive_check(result::BayesianDSGE{T};
                                    data::Union{Nothing,AbstractMatrix}=nothing,
                                    n_draws::Int=200,
                                    stats=nothing,
                                    threaded::Bool=true,
                                    seed::Union{Nothing,Integer}=nothing,
                                    rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    spec = _as_compiled_spec(result.spec)
    observables = isempty(result.observables) ?
        (spec.augmented ? copy(spec.original_endog) : copy(spec.endog)) :
        result.observables
    if data === nothing
        isempty(result.data) &&
            throw(ArgumentError("result carries no stored data; pass data=... explicitly"))
        data = result.data
    end
    # Observed data → T_obs × n_obs orientation for the stats function
    data_no = _orient_data(data, length(observables), T)
    Y_obs = Matrix{T}(data_no')
    T_obs = size(Y_obs, 1)

    stats_fn = stats === nothing ? _make_default_stats(observables) : stats
    obs_names, obs_vals = _stat_pairs(stats_fn(Y_obs))

    n_total = size(result.theta_draws, 1)
    n_use = min(n_draws, n_total)
    idx = n_use == n_total ? collect(1:n_total) : randperm(rng, n_total)[1:n_use]
    thetas = result.theta_draws[idx, :]

    stat_names, rep_mat, n_eff = _predictive_stats_loop(
        spec, thetas, result.param_names, observables, T_obs, stats_fn,
        result.solver, result.solver_kwargs, rng; threaded=threaded)

    skipped = n_use - n_eff
    skipped > n_use ÷ 10 &&
        @warn "posterior_predictive_check: $skipped of $n_use posterior draws failed " *
              "to solve and were dropped"
    n_eff == 0 &&
        throw(ArgumentError("no posterior draw produced a valid replication"))

    n_stats = length(obs_names)
    pvals = zeros(T, n_stats)
    for j in 1:n_stats
        pvals[j] = mean(rep_mat[:, j] .>= obs_vals[j])
    end

    return PosteriorPredictiveCheck{T}(obs_names, Vector{T}(obs_vals), rep_mat,
                                       pvals, n_use, n_eff)
end

function Base.show(io::IO, ppr::PriorPredictiveResult{T}) where {T}
    header = Any[
        "Prior draws"      ppr.n_draws;
        "Effective draws"  ppr.n_effective;
        "Periods"          ppr.T_periods;
        "Statistics"       length(ppr.stat_names);
    ]
    _pretty_table(io, header;
        title="Prior Predictive Analysis",
        column_labels=["", ""],
        alignment=[:l, :r])
    ppr.n_effective == 0 && return
    n_stats = length(ppr.stat_names)
    data = Matrix{Any}(undef, n_stats, 6)
    for j in 1:n_stats
        col = ppr.stats[:, j]
        q = quantile(col, [0.05, 0.5, 0.95])
        data[j, 1] = ppr.stat_names[j]
        data[j, 2] = _fmt(mean(col); digits=4)
        data[j, 3] = _fmt(std(col); digits=4)
        data[j, 4] = _fmt(q[1]; digits=4)
        data[j, 5] = _fmt(q[2]; digits=4)
        data[j, 6] = _fmt(q[3]; digits=4)
    end
    _pretty_table(io, data;
        title="Prior Predictive Distribution of Statistics",
        column_labels=["Statistic", "Mean", "Std", "5%", "50%", "95%"],
        alignment=[:l, :r, :r, :r, :r, :r])
end

function Base.show(io::IO, ppc::PosteriorPredictiveCheck{T}) where {T}
    header = Any[
        "Posterior draws"  ppc.n_draws;
        "Effective draws"  ppc.n_effective;
        "Statistics"       length(ppc.stat_names);
    ]
    _pretty_table(io, header;
        title="Posterior Predictive Check",
        column_labels=["", ""],
        alignment=[:l, :r])
    n_stats = length(ppc.stat_names)
    data = Matrix{Any}(undef, n_stats, 6)
    for j in 1:n_stats
        col = ppc.replicated[:, j]
        q = quantile(col, [0.05, 0.95])
        p = ppc.p_values[j]
        data[j, 1] = ppc.stat_names[j]
        data[j, 2] = _fmt(ppc.observed[j]; digits=4)
        data[j, 3] = _fmt(mean(col); digits=4)
        data[j, 4] = _fmt(q[1]; digits=4)
        data[j, 5] = _fmt(q[2]; digits=4)
        data[j, 6] = string(_format_pvalue(p), (p < 0.05 || p > 0.95) ? " *" : "")
    end
    _pretty_table(io, data;
        title="Observed vs Replicated (p = P(rep ≥ obs); * = extreme)",
        column_labels=["Statistic", "Observed", "Rep. mean", "Rep. 5%", "Rep. 95%", "p-value"],
        alignment=[:l, :r, :r, :r, :r, :r])
end

# =============================================================================
# Bayesian DSGE IRF — posterior credible bands
# =============================================================================

"""
    irf(result::BayesianDSGE{T}, horizon::Int;
        n_draws::Int=200,
        quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO,
        solver::Symbol=:gensys,
        solver_kwargs::NamedTuple=NamedTuple(),
        threaded::Bool=true,
        rng::AbstractRNG=Random.default_rng(),
        seed::Union{Integer,Nothing}=nothing) -> BayesianImpulseResponse{T}

Compute Bayesian impulse responses with posterior credible bands.

For each of `n_draws` randomly selected posterior parameter draws, re-solves
the DSGE model and computes analytical IRFs. Reports pointwise posterior median
and quantile bands.

# Arguments
- `result::BayesianDSGE{T}`: Bayesian DSGE estimation result.
- `horizon::Int`: impulse-response horizon.

# Keyword Arguments
- `n_draws::Int=200`: number of posterior draws to subsample.
- `quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO)`: quantile levels for credible bands (default `[0.16, 0.5, 0.84]`).
- `solver::Symbol=:gensys`: DSGE solver used when re-solving at each parameter draw.
- `solver_kwargs::NamedTuple=NamedTuple()`: keyword arguments forwarded to the solver.
- `threaded::Bool=true`: evaluate draws and quantile reductions in parallel across threads.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for draw subsampling.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `BayesianImpulseResponse{T}`: pointwise posterior median and credible bands across horizons, variables, and shocks.

# References
- Herbst, E. & Schorfheide, F. (2015). *Bayesian Estimation of DSGE Models*.
  Princeton University Press.
"""
function irf(result::BayesianDSGE{T}, horizon::Int;
             n_draws::Int=200,
             quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO),
             solver::Symbol=:gensys,
             solver_kwargs::NamedTuple=NamedTuple(),
             threaded::Bool=true,
             rng::AbstractRNG=Random.default_rng(),
             seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    q_vec = T.(_validate_quantiles(quantiles))
    spec = _as_compiled_spec(result.spec)
    n_draws_total = size(result.theta_draws, 1)
    n_sim = min(n_draws, n_draws_total)

    # Determine output dimensions from a reference IRF at the posterior mode solution
    ref_irf = irf(result.solution, horizon)
    n_vars = length(ref_irf.variables)
    n_shocks = length(ref_irf.shocks)
    var_names = ref_irf.variables
    shock_names = ref_irf.shocks

    # Pre-draw indices sequentially, evaluate in parallel into indexed slots (#948)
    draw_indices = randperm(rng, n_draws_total)[1:n_sim]
    slots = Vector{Union{Nothing,Array{T,3}}}(nothing, n_sim)
    eff_solver_kwargs = if solver in (:projection, :pfi) && threaded && Threads.nthreads() > 1
        merge(solver_kwargs, (threaded=false,))
    else
        solver_kwargs
    end

    function _run_irf_draw!(s::Int)
        theta = Vector{T}(result.theta_draws[draw_indices[s], :])
        try
            _suppress_warnings() do
                sol, _ = _build_solution_at_theta(spec, result.param_names, theta,
                                                   spec.endog, nothing, solver, eff_solver_kwargs;
                                                   build_observation=false)
                if sol isa DSGESolution && (!is_determined(sol))
                    return
                end
                irf_i = irf(sol, horizon)
                slots[s] = irf_i.values
            end
        catch e
            _benign_solve_error(e) || rethrow(e)
        end
        return nothing
    end

    _parallel_for(_run_irf_draw!, n_sim; threaded=threaded)

    all_irfs = Array{T,3}[arr for arr in slots if arr !== nothing]
    n_valid = length(all_irfs)
    n_skipped = n_sim - n_valid
    n_skipped > 0 && @warn "Bayesian IRF: skipped $(n_skipped)/$(n_sim) posterior draws " *
        "($(round(100*n_skipped/n_sim; digits=1))%) that failed to solve; bands conditioned on $(n_valid) draws."
    n_valid == 0 && throw(ConvergenceError(
        "irf(::BayesianDSGE): all $n_sim posterior draws failed to produce valid IRFs — inspect posterior parameter support or solver convergence.";
        iters=n_sim))

    # Stack into (n_valid x H x n_vars x n_shocks) array
    stacked = zeros(T, n_valid, horizon, n_vars, n_shocks)
    for (s, arr) in enumerate(all_irfs)
        stacked[s, :, :, :] = arr
    end

    # Compute quantiles
    irf_q, irf_m = compute_posterior_quantiles(stacked, q_vec; threaded=(threaded && Threads.nthreads() > 1))

    BayesianImpulseResponse{T}(irf_q, irf_m, horizon, var_names, shock_names, q_vec, stacked,
                               n_sim, n_valid, n_skipped)
end

# =============================================================================
# Bayesian DSGE FEVD — posterior credible bands
# =============================================================================

"""
    fevd(result::BayesianDSGE{T}, horizon::Int;
         n_draws::Int=200,
         quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO,
         solver::Symbol=:gensys,
         solver_kwargs::NamedTuple=NamedTuple(),
         threaded::Bool=true,
         rng::AbstractRNG=Random.default_rng(),
         seed::Union{Integer,Nothing}=nothing) -> BayesianFEVD{T}

Compute Bayesian forecast error variance decomposition with posterior credible bands.

For each of `n_draws` randomly selected posterior parameter draws, re-solves
the DSGE model and computes FEVD proportions. Reports pointwise posterior median
and quantile bands.

# Arguments
- `result::BayesianDSGE{T}`: Bayesian DSGE estimation result.
- `horizon::Int`: forecast horizon.

# Keyword Arguments
- `n_draws::Int=200`: number of posterior draws to subsample.
- `quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO)`: quantile levels for credible bands (default `[0.16, 0.5, 0.84]`).
- `solver::Symbol=:gensys`: DSGE solver used when re-solving at each parameter draw.
- `solver_kwargs::NamedTuple=NamedTuple()`: keyword arguments forwarded to the solver.
- `threaded::Bool=true`: evaluate draws and quantile reductions in parallel across threads.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for draw subsampling.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `BayesianFEVD{T}`: pointwise posterior median and credible bands for FEVD proportions.
"""
function fevd(result::BayesianDSGE{T}, horizon::Int;
              n_draws::Int=200,
              quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO),
              solver::Symbol=:gensys,
              solver_kwargs::NamedTuple=NamedTuple(),
              threaded::Bool=true,
              rng::AbstractRNG=Random.default_rng(),
              seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    q_vec = T.(_validate_quantiles(quantiles))
    spec = _as_compiled_spec(result.spec)
    n_draws_total = size(result.theta_draws, 1)
    n_sim = min(n_draws, n_draws_total)

    # Reference dimensions from posterior mode
    ref_fevd = fevd(result.solution, horizon)
    n_vars = length(ref_fevd.variables)
    n_shocks = length(ref_fevd.shocks)
    var_names = ref_fevd.variables
    shock_names = ref_fevd.shocks

    # Pre-draw indices sequentially, evaluate in parallel into indexed slots (#948)
    draw_indices = randperm(rng, n_draws_total)[1:n_sim]
    slots = Vector{Union{Nothing,Array{T,3}}}(nothing, n_sim)
    eff_solver_kwargs = if solver in (:projection, :pfi) && threaded && Threads.nthreads() > 1
        merge(solver_kwargs, (threaded=false,))
    else
        solver_kwargs
    end

    function _run_fevd_draw!(s::Int)
        theta = Vector{T}(result.theta_draws[draw_indices[s], :])
        try
            _suppress_warnings() do
                sol, _ = _build_solution_at_theta(spec, result.param_names, theta,
                                                   spec.endog, nothing, solver, eff_solver_kwargs;
                                                   build_observation=false)
                if sol isa DSGESolution && (!is_determined(sol))
                    return
                end
                fevd_i = fevd(sol, horizon)
                slots[s] = fevd_i.proportions
            end
        catch e
            _benign_solve_error(e) || rethrow(e)
        end
        return nothing
    end

    _parallel_for(_run_fevd_draw!, n_sim; threaded=threaded)

    all_fevds = Array{T,3}[arr for arr in slots if arr !== nothing]
    n_valid = length(all_fevds)
    n_skipped = n_sim - n_valid
    n_skipped > 0 && @warn "Bayesian FEVD: skipped $(n_skipped)/$(n_sim) posterior draws " *
        "($(round(100*n_skipped/n_sim; digits=1))%) that failed to solve; bands conditioned on $(n_valid) draws."
    n_valid == 0 && throw(ConvergenceError(
        "fevd(::BayesianDSGE): all $n_sim posterior draws failed to produce valid FEVDs — inspect posterior parameter support or solver convergence.";
        iters=n_sim))

    # Stack: FEVD proportions are (n_vars × n_shocks × horizon) — keep that order so
    # BayesianFEVD matches FEVD.proportions axis layout (#527).
    stacked = zeros(T, n_valid, n_vars, n_shocks, horizon)
    for (s, arr) in enumerate(all_fevds)
        for h in 1:horizon, v in 1:n_vars, sh in 1:n_shocks
            stacked[s, v, sh, h] = arr[v, sh, h]
        end
    end

    fevd_q, fevd_m = compute_posterior_quantiles(stacked, q_vec; threaded=(threaded && Threads.nthreads() > 1))

    BayesianFEVD{T}(fevd_q, fevd_m, horizon, var_names, shock_names, q_vec,
                    n_sim, n_valid, n_skipped)
end

# =============================================================================
# Bayesian DSGE Simulation — posterior predictive bands
# =============================================================================

"""
    simulate(result::BayesianDSGE{T}, T_periods::Int;
             n_draws::Int=200,
             quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO,
             solver::Symbol=:gensys,
             solver_kwargs::NamedTuple=NamedTuple(),
             threaded::Bool=true,
             seed::Union{Nothing,Integer}=nothing,
             rng::AbstractRNG=Random.default_rng()) -> BayesianDSGESimulation{T}

Simulate from the posterior predictive distribution with credible bands.

For each of `n_draws` randomly selected posterior parameter draws, re-solves
the DSGE model and simulates `T_periods` forward. Reports pointwise posterior
median and quantile bands.

# Arguments
- `result::BayesianDSGE{T}`: Bayesian DSGE estimation result.
- `T_periods::Int`: number of periods to simulate per posterior draw.

# Keyword Arguments
- `n_draws::Int=200`: number of posterior draws to subsample.
- `quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO)`: quantile levels for credible bands (default `[0.16, 0.5, 0.84]`).
- `solver::Symbol=:gensys`: DSGE solver used when re-solving at each parameter draw.
- `solver_kwargs::NamedTuple=NamedTuple()`: keyword arguments forwarded to the solver.
- `threaded::Bool=true`: evaluate draws across threads with thread-count-invariant per-draw RNG streams.
- `seed::Union{Nothing,Integer}=nothing`: owns the RNG when given (overrides `rng`) and is recorded on `result.manifest`.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for draw selection and shock simulation.
- `burnin::Int=0`: optional initial burn-in periods discarded on deterministic/nonlinear solution `simulate` dispatches.
- `levels::Bool=false`: return simulated series in levels rather than steady-state deviations on sticky-information and general-equilibrium information solution dispatches.

# Returns
- `BayesianDSGESimulation{T}`: posterior predictive simulation paths, median, and credible bands.
"""
function simulate(result::BayesianDSGE{T}, T_periods::Int;
                   n_draws::Int=200,
                   quantiles::Vector{<:Real}=T.(DEFAULT_QUANTILES_MACRO),
                   solver::Symbol=:gensys,
                   solver_kwargs::NamedTuple=NamedTuple(),
                   threaded::Bool=true,
                   seed::Union{Nothing,Integer}=nothing,
                   rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    _validate_quantiles(quantiles)
    rng = _resolve_repro_rng(rng, seed)
    spec = _as_compiled_spec(result.spec)
    n_draws_total = size(result.theta_draws, 1)
    n_sim = min(n_draws, n_draws_total)

    # Determine n_vars from spec
    n_vars = spec.augmented ? length(spec.original_endog) : spec.n_endog
    var_names = spec.augmented ? [string(s) for s in spec.original_endog] :
                                 [string(s) for s in spec.endog]

    # Pre-draw indices and per-draw seeds sequentially so threaded=false == threaded=true and 1T == NT (#948)
    draw_indices = randperm(rng, n_draws_total)[1:n_sim]
    sim_seeds = rand(rng, UInt64, n_sim)
    slots = Vector{Union{Nothing,Matrix{T}}}(nothing, n_sim)
    eff_solver_kwargs = if solver in (:projection, :pfi) && threaded && Threads.nthreads() > 1
        merge(solver_kwargs, (threaded=false,))
    else
        solver_kwargs
    end

    function _run_sim_draw!(s::Int)
        local_rng = Random.Xoshiro(sim_seeds[s])
        theta = Vector{T}(result.theta_draws[draw_indices[s], :])
        try
            _suppress_warnings() do
                sol, _ = _build_solution_at_theta(spec, result.param_names, theta,
                                                   spec.endog, nothing, solver, eff_solver_kwargs;
                                                   build_observation=false)
                if sol isa DSGESolution && (!is_determined(sol))
                    return
                end
                slots[s] = Matrix{T}(simulate(sol, T_periods; rng=local_rng))
            end
        catch e
            _benign_solve_error(e) || rethrow(e)
        end
        return nothing
    end

    _parallel_for(_run_sim_draw!, n_sim; threaded=threaded)

    all_paths_list = Matrix{T}[p for p in slots if p !== nothing]
    n_valid = length(all_paths_list)
    n_skipped = n_sim - n_valid
    n_skipped > 0 && @warn "Bayesian simulate: skipped $(n_skipped)/$(n_sim) posterior draws " *
        "($(round(100*n_skipped/n_sim; digits=1))%) that failed to solve; bands conditioned on $(n_valid) draws."
    n_valid == 0 && throw(ConvergenceError(
        "simulate(::BayesianDSGE): all $n_sim posterior draws failed to produce valid simulations — inspect posterior parameter support or solver convergence.";
        iters=n_sim))

    # Stack into (n_valid x T_periods x n_vars)
    stacked = zeros(T, n_valid, T_periods, n_vars)
    for (s, path) in enumerate(all_paths_list)
        stacked[s, :, :] = path
    end

    q_vec = T.(quantiles)
    sim_q, sim_m = compute_posterior_quantiles(stacked, q_vec; threaded=(threaded && Threads.nthreads() > 1))

    sim_manifest = capture_manifest(; seed=seed, rng=rng, data=result, settings=Dict{String,Any}(
        "T_periods" => T_periods, "n_draws" => n_sim, "solver" => String(solver),
        "solver_kwargs" => _plain_nt_settings(solver_kwargs),
        "quantiles" => Float64.(q_vec)))
    BayesianDSGESimulation{T}(sim_q, sim_m, T_periods, var_names, q_vec, stacked;
                              manifest=sim_manifest)
end

# =============================================================================
# StatsAPI
# =============================================================================

StatsAPI.coef(m::BayesianDSGE) = vec(mean(m.theta_draws, dims=1))
StatsAPI.islinear(::BayesianDSGE) = false

# =============================================================================
# Show
# =============================================================================

function _show_bayesian_dsge(io::IO, result::BayesianDSGE{T};
                             conf_level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(conf_level)
    q_lo, _, q_hi = _conf_level_to_quantiles(lv)
    lo_lbl = _quantile_pct_label(q_lo)
    hi_lbl = _quantile_pct_label(q_hi)

    n_draws, n_params = size(result.theta_draws)
    ps = posterior_summary(result; conf_level=lv)

    # Summary table
    fail_share = result.n_lik_evals > 0 ?
        _fmt_pct(result.n_failed_draws / result.n_lik_evals; digits=1) : "0.0%"
    spec_data = Any[
        "Method"                string(result.method);
        "Parameters"            n_params;
        "Posterior draws"       n_draws;
        "Log marginal lik."     _fmt(result.log_marginal_likelihood);
        "Acceptance rate"       _fmt(result.acceptance_rate);
        "Tempering stages"      length(result.phi_schedule);
        "Failed lik. evals"     string(result.n_failed_draws, " / ", result.n_lik_evals,
                                       " (", fail_share, ")");
        "Solution built at"     string(result.solved_at);
    ]
    _pretty_table(io, spec_data;
        title="Bayesian DSGE Estimation",
        column_labels=["", ""],
        alignment=[:l, :r])

    # Posterior summary table — mark low-ESS parameters (RWMH only) with †
    pnames = [string(s) * (get(ps[s], :low_ess, zero(T)) == one(T) ? " †" : "")
              for s in result.param_names]
    means = [ps[n][:mean] for n in result.param_names]
    stds = [ps[n][:std] for n in result.param_names]
    medians = [ps[n][:median] for n in result.param_names]
    ci_lo = [ps[n][:ci_lower] for n in result.param_names]
    ci_hi = [ps[n][:ci_upper] for n in result.param_names]

    _bayesian_summary_table(io, "Posterior Summary", pnames, means, stds,
                            ci_lo, medians, ci_hi; conf_level=lv)

    if any(get(ps[s], :low_ess, zero(T)) == one(T) for s in result.param_names)
        _show_note(io, "† bulk ESS below threshold — credible intervals may be unreliable.")
    end

    # Prior vs posterior table (min_ess=0: the ESS warning already fired above)
    pt = prior_posterior_table(result; min_ess=0, conf_level=lv)
    if !isempty(pt)
        n_rows = length(pt)
        pp_data = Matrix{Any}(undef, n_rows, 8)
        for (ri, row) in enumerate(pt)
            pp_data[ri, 1] = string(row.param)
            pp_data[ri, 2] = row.prior_dist
            pp_data[ri, 3] = _fmt(row.prior_mean)
            pp_data[ri, 4] = _fmt(row.prior_std)
            pp_data[ri, 5] = _fmt(row.post_mean)
            pp_data[ri, 6] = _fmt(row.post_std)
            pp_data[ri, 7] = _fmt(row.ci_lower)
            pp_data[ri, 8] = _fmt(row.ci_upper)
        end
        _pretty_table(io, pp_data;
            title="Prior vs Posterior",
            column_labels=["Parameter", "Prior", "Prior Mean", "Prior Std",
                          "Post Mean", "Post Std", lo_lbl, hi_lbl],
            alignment=[:l, :l, :r, :r, :r, :r, :r, :r])
    end
    _manifest_footer(io, result.manifest)
end

Base.show(io::IO, result::BayesianDSGE) = _show_bayesian_dsge(io, result)

function Base.show(io::IO, result::BayesianDSGESimulation{T}) where {T}
    if get(io, :compact, false)
        print(io, "BayesianDSGESimulation{$T}(T=$(result.T_periods), vars=$(length(result.variables)), draws=$(size(result.all_paths, 1)))")
        return
    end
    n_v = length(result.variables)
    v_str = n_v <= 6 ? join(result.variables, ", ") :
        string(join(result.variables[1:6], ", "), ", … ($n_v total)")
    q_str = isempty(result.quantile_levels) ? "—" :
        join(_fmt_pct.(result.quantile_levels; digits=1), ", ")
    spec = Any[
        "Periods"        result.T_periods;
        "Variables"      n_v;
        "Variable names" v_str;
        "Draws"          size(result.all_paths, 1);
        "Quantiles"      q_str;
    ]
    _pretty_table(io, spec;
        title="Bayesian DSGE Simulation",
        column_labels=["", ""],
        alignment=[:l, :r])
    _manifest_footer(io, result.manifest)
end

"""
    reproduce(result::BayesianDSGE) -> ReproReport

Re-run [`estimate_dsge_bayes`](@ref) from the recorded seed and settings and
compare `theta_draws` / `log_marginal_likelihood` bit-for-bit. Requires
`estimate_dsge_bayes(...; seed=N)`; without a recorded seed `matched` is
`missing`. A changed thread count is reported as the legitimate mismatch it is.
"""
function reproduce(result::BayesianDSGE)
    m = result.manifest
    m === nothing && return _no_manifest_report("BayesianDSGE")
    m.seed === nothing && return _no_seed_report(m, "estimate_dsge_bayes(...; seed=N)")
    s = m.settings
    method_raw = Symbol(get(s, "method", String(result.method)))
    est_method = method_raw === :mh ? :rwmh : method_raw
    T = eltype(result.theta_draws)
    theta0 = Vector{T}(get(s, "theta0", vec(mean(result.theta_draws; dims=1))))
    priors = Dict{Symbol,Distribution}(
        result.priors.param_names[i] => result.priors.distributions[i]
        for i in eachindex(result.priors.param_names))
    n_mh_steps = Int(get(s, "n_mh_steps", 1))
    n_draws = Int(get(s, "n_draws", get(s, "n_smc", size(result.theta_draws, 1))))
    n_particles = Int(get(s, "n_particles", 500))
    burnin = Int(get(s, "burnin", 0))
    ess_target = Float64(get(s, "ess_target", 0.5))
    keep_burnin = Bool(get(s, "keep_burnin", false))
    transform = Bool(get(s, "transform", true))
    proposal = Symbol(get(s, "proposal", "adaptive"))
    n_blocks = Int(get(s, "n_blocks", 1))
    n_chains = Int(get(s, "n_chains", result.n_chains))
    da_raw = get(s, "delayed_acceptance", false)
    delayed_acceptance = da_raw isa AbstractString ? Symbol(da_raw) : Bool(da_raw)
    screen_method = Symbol(get(s, "screen_method", "pf"))
    filter_sym = Symbol(get(s, "filter", "auto"))
    mutation_sym = Symbol(get(s, "mutation", "rwmh"))
    n_screen_raw = get(s, "n_screen", nothing)
    n_screen = n_screen_raw === nothing ? nothing : Int(n_screen_raw)
    proposal_scale = Float64(get(s, "proposal_scale", 0.01))
    adapt_interval = Int(get(s, "adapt_interval", 100))
    max_stages = Int(get(s, "max_stages", 500))
    min_dphi = Float64(get(s, "min_dphi", 1e-10))
    step_size = Float64(get(s, "step_size", 0.0))
    n_leapfrog = Int(get(s, "n_leapfrog", 10))
    adapt_delta_raw = get(s, "adapt_delta", nothing)
    adapt_delta = adapt_delta_raw === nothing ? nothing : Float64(adapt_delta_raw)
    max_tree_depth = Int(get(s, "max_tree_depth", 10))
    mass_matrix = Symbol(get(s, "mass_matrix", "diagonal"))
    fresh = if haskey(result.solver_kwargs, :estimation_problem) || !(result.spec isa _CompiledSpec)
        _reproduce_estimation_result(result)
    elseif _spec_has_household(result.spec)
        estimate_dsge_bayes(result.spec, result.data, theta0;
            priors=priors, method=est_method, observables=result.observables,
            measurement_error=result.measurement_error, seed=m.seed,
            n_mh_steps=n_mh_steps, n_draws=n_draws,
            n_particles=n_particles, burnin=burnin, ess_target=ess_target,
            n_blocks=n_blocks, n_chains=n_chains,
            proposal=proposal, transform=transform,
            proposal_scale=proposal_scale, adapt_interval=adapt_interval,
            ha_method=result.solver, ha_kwargs=result.solver_kwargs)
    else
        estimate_dsge_bayes(result.spec, result.data, theta0;
            priors=priors, method=est_method, observables=result.observables,
            measurement_error=result.measurement_error, seed=m.seed,
            n_mh_steps=n_mh_steps, n_draws=n_draws,
            n_particles=n_particles, burnin=burnin, ess_target=ess_target,
            n_blocks=n_blocks, n_chains=n_chains,
            delayed_acceptance=delayed_acceptance, screen_method=screen_method,
            filter=filter_sym, mutation=mutation_sym, n_screen=n_screen,
            max_stages=max_stages, min_dphi=min_dphi,
            step_size=step_size, n_leapfrog=n_leapfrog,
            adapt_delta=adapt_delta, max_tree_depth=max_tree_depth,
            mass_matrix=mass_matrix,
            keep_burnin=keep_burnin, transform=transform, proposal=proposal,
            solver=result.solver, solver_kwargs=result.solver_kwargs,
            prefilter=:none, observation_trends=result.trends, warn_trends=false)
    end
    diffs = [
        _repro_field_diff("theta_draws", result.theta_draws, fresh.theta_draws),
        _repro_field_diff("log_marginal_likelihood",
                          [result.log_marginal_likelihood], [fresh.log_marginal_likelihood]),
    ]
    return _finalize_repro(diffs, m)
end

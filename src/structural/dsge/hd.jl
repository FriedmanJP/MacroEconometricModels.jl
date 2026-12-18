# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Historical decomposition for DSGE models (linear and nonlinear).

Decomposes observed variable movements into contributions from individual structural shocks
plus initial conditions.

For linear DSGE: uses the Kalman smoother to recover smoothed shocks and the
structural MA representation to attribute movements to each shock.
Theory: y_t = Σ_{s=0}^{t-1} Θ_s ε_{t-s} + initial_conditions
where Θ_s = Z_dec * G1^s * impact (structural MA coefficients at lag s).

For nonlinear DSGE: uses the FFBSi particle smoother to recover smoothed shocks and
counterfactual simulation to attribute movements to each shock.

References:
- Herbst, E. & Schorfheide, F. (2015). Bayesian Estimation of DSGE Models. Ch. 6.
- Canova, F. (2007). Methods for Applied Macroeconomic Research. Ch. 7.
- Godsill, S. J., Doucet, A., & West, M. (2004). Monte Carlo smoothing for nonlinear
  time series. JASA, 99(465), 156-168.
"""


"""
    _resolve_me_hd(measurement_error, spec, data, observables) -> Union{Nothing, Vector}

Resolve `measurement_error=:auto` against the observable columns of `data`
(T_obs × n_endog, levels) before the observation equation is built, so that the
`historical_decomposition` methods accept the same `:auto` convention as
`estimate_dsge_bayes`. `nothing` and explicit vectors pass through unchanged.
"""
function _resolve_me_hd(measurement_error, spec::_CompiledSpec{T}, data::AbstractMatrix,
                         observables::Vector{Symbol}) where {T<:AbstractFloat}
    measurement_error isa Symbol || return measurement_error
    n_obs = length(observables)
    if size(data, 2) == n_obs && n_obs != spec.n_endog
        data_obs = permutedims(Matrix{T}(T.(data)))
        return _resolve_measurement_error(measurement_error, data_obs, observables)
    end
    obs_indices = [findfirst(==(obs), spec.endog) for obs in observables]
    # Unknown observables fall through: _build_observation_equation raises the error
    any(isnothing, obs_indices) && return measurement_error
    data_obs = permutedims(Matrix{T}(T.(data[:, Vector{Int}(obs_indices)])))
    return _resolve_measurement_error(measurement_error, data_obs, observables)
end

function _dsge_hd_extract_ts(spec::_CompiledSpec{T}, d::TimeSeriesData,
                             observables::Vector{Symbol}) where {T<:AbstractFloat}
    obs_eff = if isempty(observables)
        Symbol[Symbol(v) for v in d.varnames if Symbol(v) in spec.endog]
    else
        observables
    end
    isempty(obs_eff) && throw(ArgumentError(
        "historical_decomposition: no observables specified and none of TimeSeriesData columns $(d.varnames) match model endogenous variables $(spec.endog)"))
    T_obs = d.T_obs
    mat = zeros(T, T_obs, spec.n_endog)
    for i in 1:spec.n_endog
        ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[i]
        fill!(@view(mat[:, i]), ss_val)
    end
    col_names = string.(d.varnames)
    matched_all_obs = true
    for (j, vn) in enumerate(col_names)
        idx = findfirst(==(Symbol(vn)), spec.endog)
        if idx !== nothing
            @inbounds for t in 1:T_obs
                mat[t, idx] = T(d.data[t, j])
            end
        end
    end
    for obs in obs_eff
        if !(string(obs) in col_names)
            matched_all_obs = false
            break
        end
    end
    if !matched_all_obs
        if d.n_vars == length(obs_eff)
            for (j, obs) in enumerate(obs_eff)
                idx = findfirst(==(obs), spec.endog)
                idx === nothing && throw(ArgumentError(
                    "historical_decomposition: observable :$obs not found in model endogenous variables $(spec.endog)"))
                @inbounds for t in 1:T_obs
                    mat[t, idx] = T(d.data[t, j])
                end
            end
        else
            throw(ArgumentError(
                "historical_decomposition: TimeSeriesData columns $(d.varnames) do not contain requested observables $obs_eff"))
        end
    end
    return mat, obs_eff
end

"""
    historical_decomposition(sol::DSGESolution{T}, data::AbstractMatrix,
                              observables::Vector{Symbol};
                              states=:observables, measurement_error=nothing) -> HistoricalDecomposition{T}

Compute historical decomposition for a linear DSGE model.

Decomposes observed data into contributions from each structural shock plus initial conditions
using the Kalman smoother to extract smoothed shocks and the structural MA representation.

# Arguments
- `sol::DSGESolution{T}`: Solved linear DSGE model
- `data::AbstractMatrix`: T_obs × n_endog matrix of data in LEVELS
- `observables::Vector{Symbol}`: Which endogenous variables are observed

# Keyword Arguments
- `states::Symbol=:observables`: Decompose `:observables` (default) or `:all` states
- `measurement_error`: Vector of measurement error std devs, `:auto` (per-observable,
  10% of each series' variance), or `nothing` for zero ME (requires `n_obs ≤ n_shocks`)

# Returns
`HistoricalDecomposition{T}` with:
- `contributions`: T_obs × n_vars × n_shocks shock contribution array
- `initial_conditions`: T_obs × n_vars initial condition component
- `actual`: T_obs × n_vars actual data in deviations from steady state
- `shocks`: T_obs × n_shocks smoothed structural shocks
- `method`: `:dsge_linear`

# Examples
```julia
econ = @model HDExample begin
    @parameters rho = 0.8
    @variables y
    @shocks eps
    @equations begin
        y[t] = rho * y[t-1] + eps[t]
    end
end
sol = solve(econ)
sim_data = simulate(sol, 100)
hd = historical_decomposition(sol, sim_data, [:y])
verify_decomposition(hd)
```
"""
function historical_decomposition(sol::DSGESolution{T}, data::AbstractMatrix,
                                   observables::Vector{Symbol};
                                   states::Symbol=:observables,
                                   measurement_error=nothing,
                                   dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    spec = sol.spec
    n_states = spec.n_endog
    n_shocks = spec.n_exog
    T_obs = size(data, 1)
    hd_dts = _coerce_model_dates(dates; len=T_obs)

    states in (:observables, :all) || throw(ArgumentError(
        "states must be :observables or :all, got :$states"))

    # =========================================================================
    # Step 1: Build state space
    # =========================================================================
    measurement_error = _resolve_me_hd(measurement_error, spec, data, observables)
    Z, d, H = _build_observation_equation(spec, observables, measurement_error)
    ss = _build_state_space(sol, Z, d, H)
    n_obs = length(observables)

    # Observable indices in the full state vector
    obs_indices = [findfirst(==(obs), spec.endog) for obs in observables]

    # =========================================================================
    # Step 2: Convert data to deviations from steady state (n_obs × T_obs)
    # =========================================================================
    # data is T_obs × n_endog (or T_obs × n_obs) in LEVELS; extract observable columns and subtract SS
    n_cols = size(data, 2)
    data_dev = zeros(T, n_obs, T_obs)
    if n_cols == n_obs && n_obs != n_states
        for (i, idx) in enumerate(obs_indices)
            ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[idx]
            for t in 1:T_obs
                data_dev[i, t] = T(data[t, i]) - ss_val
            end
        end
    else
        for (i, idx) in enumerate(obs_indices)
            ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[idx]
            for t in 1:T_obs
                data_dev[i, t] = T(data[t, idx]) - ss_val
            end
        end
    end

    # =========================================================================
    # Step 3: Run Kalman smoother to get smoothed shocks
    # =========================================================================
    smoother_result = _dsge_smoother_core(ss, data_dev)
    # smoothed_shocks is n_shocks × T_obs
    smoothed_shocks = smoother_result.smoothed_shocks

    # =========================================================================
    # Step 4: Compute structural MA coefficients Θ_s = Z_dec * G1^s * impact
    # =========================================================================
    # Determine the decomposition selection matrix
    if states == :all
        # Decompose all state variables
        n_vars = n_states
        Z_dec = Matrix{T}(I, n_states, n_states)
        var_names = [string(s) for s in spec.endog]
    else
        # Decompose only observables
        n_vars = n_obs
        Z_dec = Z  # n_obs × n_states selection matrix
        var_names = [string(s) for s in observables]
    end

    # Compute Θ_s for s = 0, ..., T_obs-1
    # Θ_s = Z_dec * G1^s * impact
    Theta = Vector{Matrix{T}}(undef, T_obs)
    G1_power = Matrix{T}(I, n_states, n_states)
    for s in 1:T_obs
        Theta[s] = Z_dec * G1_power * sol.impact
        G1_power = G1_power * sol.G1
    end

    # =========================================================================
    # Step 5: Compute contributions
    # HD[t, i, j] = Σ_{s=0}^{t-1} Θ_{s+1}[i, j] * ε_j(t-s)
    # =========================================================================
    # Note: shocks are n_shocks × T_obs, need T_obs × n_shocks for the loop
    shocks_mat = Matrix{T}(smoothed_shocks')  # T_obs × n_shocks

    contributions = zeros(T, T_obs, n_vars, n_shocks)
    @inbounds for t in 1:T_obs
        for i in 1:n_vars
            for j in 1:n_shocks
                val = zero(T)
                for s in 0:(t-1)
                    # Theta[s+1] is the MA coefficient at lag s
                    # shocks_mat[t-s, j] is the shock at time t-s
                    val += Theta[s+1][i, j] * shocks_mat[t-s, j]
                end
                contributions[t, i, j] = val
            end
        end
    end

    # =========================================================================
    # Step 6: Compute actual data in deviations (T_obs × n_vars)
    # =========================================================================
    if states == :all
        actual = zeros(T, T_obs, n_states)
        for i in 1:n_states
            ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[i]
            for t in 1:T_obs
                actual[t, i] = T(data[t, i]) - ss_val
            end
        end
    else
        # For observables: transpose data_dev back to T_obs × n_obs
        actual = Matrix{T}(data_dev')
    end

    # =========================================================================
    # Step 7: Initial conditions = actual - sum of contributions
    # =========================================================================
    initial_conditions = _compute_initial_conditions(actual, contributions)

    # Shock names
    shock_names = [string(s) for s in spec.exog]

    return HistoricalDecomposition{T}(
        contributions, initial_conditions, actual, shocks_mat, T_obs,
        var_names, shock_names, :dsge_linear; dates=hd_dts
    )
end

function historical_decomposition(sol::DSGESolution{T}, d::TimeSeriesData,
                                   observables::Vector{Symbol}=Symbol[];
                                   dates::Union{Nothing,AbstractVector}=_ts_dates(d),
                                   kwargs...) where {T<:AbstractFloat}
    mat, obs_eff = _dsge_hd_extract_ts(sol.spec, d, observables)
    return historical_decomposition(sol, mat, obs_eff; dates=dates, kwargs...)
end

# =============================================================================
# Nonlinear DSGE historical decomposition — counterfactual simulation
# =============================================================================

"""
    historical_decomposition(sol::PerturbationSolution{T}, data::AbstractMatrix,
                              observables::Vector{Symbol};
                              states::Symbol=:observables,
                              measurement_error=nothing,
                              n_particles::Int=1000, n_back::Int=100,
                              rng::AbstractRNG=Random.default_rng(),
                              seed::Union{Integer,Nothing}=nothing,
                              threaded::Bool=true) -> HistoricalDecomposition{T}

Compute historical decomposition for a nonlinear (higher-order perturbation) DSGE model.

Uses the FFBSi particle smoother to recover smoothed shocks, then performs counterfactual
simulation: for each shock j, simulates the model with shock j zeroed out.
Contribution of shock j = baseline - counterfactual_without_j.

# Arguments
- `sol::PerturbationSolution{T}`: Higher-order perturbation solution
- `data::AbstractMatrix`: T_obs × n_endog matrix of data in LEVELS
- `observables::Vector{Symbol}`: Which endogenous variables are observed

# Keyword Arguments
- `states::Symbol=:observables`: Decompose `:observables` (default) or `:all` states
- `measurement_error=nothing`: Vector of measurement error std devs, `:auto` (per-observable,
  10% of each series' variance), or `nothing` for zero ME (requires `n_obs ≤ n_shocks`)
- `n_particles::Int=1000`: Number of forward particles for the smoother
- `n_back::Int=100`: Number of backward trajectories for the smoother
- `rng::AbstractRNG=Random.default_rng()`: Random number generator
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`
- `threaded::Bool=true`: Parallelize the backward simulation pass of the particle smoother

# Returns
`HistoricalDecomposition{T}` with `method=:dsge_nonlinear`.
"""
function historical_decomposition(sol::PerturbationSolution{T}, data::AbstractMatrix,
                                   observables::Vector{Symbol};
                                   states::Symbol=:observables,
                                   measurement_error=nothing,
                                   n_particles::Int=1000, n_back::Int=100,
                                   rng::AbstractRNG=Random.default_rng(),
                                   seed::Union{Integer,Nothing}=nothing,
                                   threaded::Bool=true,
                                   dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    spec = sol.spec
    n_endog = spec.n_endog
    n_shocks = spec.n_exog
    T_obs = size(data, 1)
    hd_dts = _coerce_model_dates(dates; len=T_obs)

    states in (:observables, :all) || throw(ArgumentError(
        "states must be :observables or :all, got :$states"))

    # =========================================================================
    # Step 1: Build nonlinear state space
    # =========================================================================
    measurement_error = _resolve_me_hd(measurement_error, spec, data, observables)
    Z, d, H = _build_observation_equation(spec, observables, measurement_error)
    nss = _build_nonlinear_state_space(sol, Z, d, H)
    n_obs = length(observables)

    # Observable indices
    obs_indices = [findfirst(==(obs), spec.endog) for obs in observables]

    # =========================================================================
    # Step 2: Convert data to deviations from steady state (n_obs × T_obs)
    # =========================================================================
    n_cols = size(data, 2)
    data_dev = zeros(T, n_obs, T_obs)
    if n_cols == n_obs && n_obs != n_endog
        for (i, idx) in enumerate(obs_indices)
            ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[idx]
            for t in 1:T_obs
                data_dev[i, t] = T(data[t, i]) - ss_val
            end
        end
    else
        for (i, idx) in enumerate(obs_indices)
            ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[idx]
            for t in 1:T_obs
                data_dev[i, t] = T(data[t, idx]) - ss_val
            end
        end
    end

    # =========================================================================
    # Step 3: Run particle smoother to get smoothed shocks
    # =========================================================================
    smoother_result = _dsge_particle_smoother_core(nss, data_dev; n_particles=n_particles, n_back=n_back,
                                                   rng=rng, threaded=threaded)
    # smoothed_shocks is n_shocks × T_obs
    shocks_mat = Matrix{T}(smoother_result.smoothed_shocks')  # T_obs × n_shocks

    # =========================================================================
    # Step 4: Baseline simulation with all smoothed shocks
    # =========================================================================
    baseline_levels = simulate(sol, T_obs; shock_draws=shocks_mat)
    # Convert to deviations from steady state: T_obs × n_endog
    baseline_dev = baseline_levels .- sol.steady_state'

    # =========================================================================
    # Step 5: Determine decomposition variables
    # =========================================================================
    if states == :all
        n_vars = n_endog
        var_indices = collect(1:n_endog)
        var_names = [string(s) for s in spec.endog]
    else
        n_vars = n_obs
        var_indices = obs_indices
        var_names = [string(s) for s in observables]
    end

    # =========================================================================
    # Step 6: Counterfactual decomposition
    # For each shock j: simulate with shock j zeroed out
    # contribution_j = baseline - counterfactual_without_j
    # =========================================================================
    contributions = zeros(T, T_obs, n_vars, n_shocks)

    for j in 1:n_shocks
        # Create shock matrix with shock j zeroed out
        shocks_cf = copy(shocks_mat)
        shocks_cf[:, j] .= zero(T)

        # Simulate counterfactual
        cf_levels = simulate(sol, T_obs; shock_draws=shocks_cf)
        cf_dev = cf_levels .- sol.steady_state'

        # Contribution = baseline - counterfactual
        for (vi, vidx) in enumerate(var_indices)
            for t in 1:T_obs
                contributions[t, vi, j] = baseline_dev[t, vidx] - cf_dev[t, vidx]
            end
        end
    end

    # =========================================================================
    # Step 7: Actual data in deviations (T_obs × n_vars)
    # =========================================================================
    if states == :all
        actual = zeros(T, T_obs, n_endog)
        for i in 1:n_endog
            ss_val = isempty(spec.steady_state) ? zero(T) : spec.steady_state[i]
            for t in 1:T_obs
                actual[t, i] = T(data[t, i]) - ss_val
            end
        end
    else
        actual = Matrix{T}(data_dev')
    end

    # =========================================================================
    # Step 8: Initial conditions = actual - sum of contributions
    # =========================================================================
    initial_conditions = _compute_initial_conditions(actual, contributions)

    # Shock names
    shock_names = [string(s) for s in spec.exog]

    return HistoricalDecomposition{T}(
        contributions, initial_conditions, actual, shocks_mat, T_obs,
        var_names, shock_names, :dsge_nonlinear; dates=hd_dts
    )
end

function historical_decomposition(sol::PerturbationSolution{T}, d::TimeSeriesData,
                                   observables::Vector{Symbol}=Symbol[];
                                   dates::Union{Nothing,AbstractVector}=_ts_dates(d),
                                   kwargs...) where {T<:AbstractFloat}
    mat, obs_eff = _dsge_hd_extract_ts(sol.spec, d, observables)
    return historical_decomposition(sol, mat, obs_eff; dates=dates, kwargs...)
end

# =============================================================================
# Bayesian DSGE historical decomposition — posterior credible bands
# =============================================================================

"""
    historical_decomposition(post::BayesianDSGE{T}, data::AbstractMatrix,
                              observables::Vector{Symbol};
                              mode_only::Bool=false,
                              n_draws::Int=200,
                              quantiles::Vector{<:Real}=T[0.16, 0.5, 0.84],
                              measurement_error=nothing,
                              states::Symbol=:observables,
                              threaded::Bool=true,
                              rng::AbstractRNG=Random.default_rng()) where {T}

Compute Bayesian historical decomposition for a DSGE model with posterior credible bands.

For each of `n_draws` subsampled posterior parameter draws, re-solves the model and
computes the historical decomposition. Reports pointwise posterior mean and quantile bands.

# Arguments
- `post::BayesianDSGE{T}`: Bayesian DSGE estimation result
- `data::AbstractMatrix`: T_obs × n_endog matrix of data in LEVELS
- `observables::Vector{Symbol}`: Which endogenous variables are observed

# Keyword Arguments
- `mode_only::Bool=false`: If `true`, use posterior mode solution only (fast path),
  returning `HistoricalDecomposition{T}` with `method=:dsge_bayes_mode`
- `n_draws::Int=200`: Number of posterior draws to subsample for full Bayesian HD
- `quantiles::Vector{<:Real}=[0.16, 0.5, 0.84]`: Quantile levels for credible bands
- `measurement_error`: Vector of measurement error std devs, `:auto` (per-observable,
  10% of each series' variance), or `nothing` for zero ME (requires `n_obs ≤ n_shocks`)
- `states::Symbol=:observables`: Decompose `:observables` (default) or `:all` states
- `threaded::Bool=true`: Evaluate posterior draws and quantile reductions across threads
  with thread-count-invariant per-draw RNG streams (produces bit-identical output to
  `threaded=false`)
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for nonlinear particle smoother draws
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`

# Returns
- If `mode_only=true`: `HistoricalDecomposition{T}` with `method=:dsge_bayes_mode`
- If `mode_only=false`: `BayesianHistoricalDecomposition{T}` with `method=:dsge_bayes`

# References
- Herbst, E. & Schorfheide, F. (2015). *Bayesian Estimation of DSGE Models*.
  Princeton University Press, Ch. 6.
"""
function historical_decomposition(post::BayesianDSGE{T}, data::AbstractMatrix,
                                   observables::Vector{Symbol};
                                   mode_only::Bool=false,
                                   n_draws::Int=200,
                                   quantiles::Vector{<:Real}=T[0.16, 0.5, 0.84],
                                   measurement_error=nothing,
                                   states::Symbol=:observables,
                                   threaded::Bool=true,
                                   rng::AbstractRNG=Random.default_rng(),
                                   seed::Union{Integer,Nothing}=nothing,
                                   dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    hd_dts = _coerce_model_dates(dates; len=size(data, 1))
    # Resolve :auto once here so per-draw inner calls receive a plain vector
    # (and the resolver's warning fires once, not once per draw).
    measurement_error = _resolve_me_hd(measurement_error, post.spec, data, observables)

    # =========================================================================
    # Fast path: mode_only — use posterior mode solution directly
    # =========================================================================
    if mode_only
        mode_sol = post.solution
        if mode_sol isa DSGESolution
            hd = historical_decomposition(mode_sol, data, observables;
                                           states=states, measurement_error=measurement_error,
                                           dates=hd_dts)
        elseif mode_sol isa PerturbationSolution
            hd = historical_decomposition(mode_sol, data, observables;
                                           states=states, measurement_error=measurement_error,
                                           rng=rng, threaded=threaded, dates=hd_dts)
        else
            throw(ArgumentError(
                "historical_decomposition: unsupported solution type $(typeof(mode_sol)) for mode_only=true — expected DSGESolution or PerturbationSolution."))
        end
        # Re-wrap with Bayesian mode method tag
        return HistoricalDecomposition{T}(
            hd.contributions, hd.initial_conditions, hd.actual, hd.shocks,
            hd.T_eff, hd.variables, hd.shock_names, :dsge_bayes_mode; dates=hd_dts
        )
    end

    # =========================================================================
    # Full Bayesian: loop over posterior draws
    # =========================================================================
    spec = post.spec
    n_draws_total = size(post.theta_draws, 1)
    n_sim = min(n_draws, n_draws_total)

    # Evenly spaced subsampling
    draw_indices = if n_sim >= n_draws_total
        collect(1:n_draws_total)
    else
        step = n_draws_total / n_sim
        [round(Int, (i - 0.5) * step) + 1 for i in 1:n_sim]
    end
    draw_indices = clamp.(draw_indices, 1, n_draws_total)

    # Get reference dimensions from mode solution
    ref_hd = if post.solution isa PerturbationSolution
        historical_decomposition(post.solution, data, observables;
                                 states=states, measurement_error=measurement_error,
                                 rng=rng, threaded=threaded)
    else
        historical_decomposition(post.solution, data, observables;
                                 states=states, measurement_error=measurement_error)
    end
    T_obs = ref_hd.T_eff
    n_vars = length(ref_hd.variables)
    n_shocks = length(ref_hd.shock_names)
    var_names = ref_hd.variables
    shock_names = ref_hd.shock_names

    solver = post.solution isa DSGESolution ? post.solution.method :
             post.solution isa PerturbationSolution ? :perturbation : :gensys
    solver_kwargs = post.solution isa PerturbationSolution ?
                    merge((order=post.solution.order,), post.solver_kwargs) : NamedTuple()

    # Pre-generate deterministic per-draw seeds before parallel dispatch so
    # threaded=false and threaded=true (and 1T vs 4T) yield bit-identical results.
    hd_seeds = rand(rng, UInt64, n_sim)
    slot_contrib = Vector{Union{Nothing,Array{T,3}}}(nothing, n_sim)
    slot_init = Vector{Union{Nothing,Matrix{T}}}(nothing, n_sim)
    slot_shocks = Vector{Union{Nothing,Matrix{T}}}(nothing, n_sim)

    function _eval_one_hd(k::Int)
        local_rng = Xoshiro(hd_seeds[k])
        idx = draw_indices[k]
        theta = Vector{T}(@view post.theta_draws[idx, :])
        try
            _suppress_warnings() do
                sol_k, _ = _build_solution_at_theta(spec, post.param_names, theta,
                                                    observables, measurement_error,
                                                    solver, solver_kwargs)
                if sol_k isa DSGESolution && !is_determined(sol_k)
                    return  # skip indeterminate
                end

                hd_i = if sol_k isa PerturbationSolution
                    historical_decomposition(sol_k, data, observables;
                                             states=states,
                                             measurement_error=measurement_error,
                                             rng=local_rng, threaded=false)
                else
                    historical_decomposition(sol_k, data, observables;
                                             states=states,
                                             measurement_error=measurement_error)
                end

                slot_contrib[k] = hd_i.contributions
                slot_init[k] = hd_i.initial_conditions
                slot_shocks[k] = hd_i.shocks
            end
        catch e
            # A recoverable failed posterior HD draw is skipped; a programming error
            # (MethodError/BoundsError/…) propagates rather than being swallowed (T145/#244).
            _is_recoverable_draw_error(e) || rethrow(e)
        end
        return nothing
    end

    _parallel_for(_eval_one_hd, n_sim; threaded=threaded)

    # Compact valid draws in deterministic index order 1:n_sim
    all_contributions = Array{T,3}[]
    all_initial = Matrix{T}[]
    all_shocks = Matrix{T}[]
    for k in 1:n_sim
        c_k = slot_contrib[k]
        c_k === nothing && continue
        push!(all_contributions, c_k)
        push!(all_initial, slot_init[k]::Matrix{T})
        push!(all_shocks, slot_shocks[k]::Matrix{T})
    end

    n_valid = length(all_contributions)
    n_valid == 0 && throw(ConvergenceError(
        "historical_decomposition: all $n_sim posterior draws failed to produce valid historical decompositions — inspect posterior parameter support or solver convergence.";
        iters=n_sim))

    # =========================================================================
    # Compute quantiles and point estimates across valid draws
    # =========================================================================
    q_vec = T.(quantiles)
    nq = length(q_vec)

    contrib_q = zeros(T, T_obs, n_vars, n_shocks, nq)
    contrib_m = zeros(T, T_obs, n_vars, n_shocks)
    initial_q = zeros(T, T_obs, n_vars, nq)
    initial_m = zeros(T, T_obs, n_vars)
    shocks_m = zeros(T, T_obs, n_shocks)

    # Reconstruct actual from reference
    actual = ref_hd.actual

    function _reduce_hd_t!(t::Int)
        @inbounds for i in 1:n_vars
            # Initial conditions across draws
            d_init = T[all_initial[s][t, i] for s in 1:n_valid]
            initial_m[t, i] = Statistics.mean(d_init)
            for (qi, q) in enumerate(q_vec)
                initial_q[t, i, qi] = Statistics.quantile(d_init, q)
            end

            for j in 1:n_shocks
                d_contrib = T[all_contributions[s][t, i, j] for s in 1:n_valid]
                contrib_m[t, i, j] = Statistics.mean(d_contrib)
                for (qi, q) in enumerate(q_vec)
                    contrib_q[t, i, j, qi] = Statistics.quantile(d_contrib, q)
                end
            end
        end

        @inbounds for j in 1:n_shocks
            d_shock = T[all_shocks[s][t, j] for s in 1:n_valid]
            shocks_m[t, j] = Statistics.mean(d_shock)
        end
        return nothing
    end

    _parallel_for(_reduce_hd_t!, T_obs; threaded=(threaded && T_obs * n_vars > 64))

    return BayesianHistoricalDecomposition{T}(
        contrib_q, contrib_m, initial_q, initial_m, shocks_m, actual, T_obs,
        var_names, shock_names, q_vec, :dsge_bayes,
        n_sim, n_valid, n_sim - n_valid; dates=hd_dts
    )
end

function historical_decomposition(post::BayesianDSGE{T}, d::TimeSeriesData,
                                   observables::Vector{Symbol}=Symbol[];
                                   dates::Union{Nothing,AbstractVector}=_ts_dates(d),
                                   kwargs...) where {T<:AbstractFloat}
    mat, obs_eff = _dsge_hd_extract_ts(post.spec, d, observables)
    return historical_decomposition(post, mat, obs_eff; dates=dates, kwargs...)
end

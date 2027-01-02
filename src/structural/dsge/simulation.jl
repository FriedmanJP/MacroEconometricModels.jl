# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Stochastic simulation and IRF/FEVD bridge for DSGE solutions.
"""


function _check_dsge_sol_determinacy(sol::DSGESolution, op::AbstractString,
                                      allow_indeterminate::Bool)
    (allow_indeterminate || is_determined(sol)) && return nothing
    reason = sol.eu[1] == 0 ?
        "no stable rational-expectations equilibrium exists (eu = $(sol.eu))." :
        "equilibrium is indeterminate (eu = $(sol.eu), sunspot continuum); pass allow_indeterminate=true to evaluate the particular QZ solution."
    throw(DSGESolveError("$op: cannot evaluate on a non-determinate DSGESolution — $reason"))
end

"""
    simulate(sol::DSGESolution{T}, T_periods::Int;
             shock_draws=nothing, seed=nothing, rng=Random.default_rng(),
             allow_indeterminate=false) -> Matrix{T}

Simulate the solved DSGE model: `y_t = G1 * y_{t-1} + impact * e_t + C_sol`.

Returns `T_periods x n_endog` matrix of levels (steady state + deviations).

# Arguments
- `sol`: solved DSGE model
- `T_periods`: number of periods to simulate

# Keyword Arguments
- `shock_draws`: `T_periods x n_shocks` matrix of pre-drawn shocks in units of each shock's declared standard deviation (i.e. `Z ~ N(0, 1)`, because `sol.impact` already incorporates `σ`; default: `nothing`, draws `N(0, 1)`).
- `seed`: if given, owns the RNG (a fresh `Xoshiro(seed)`); wins over `rng`
- `rng`: random number generator (default: `Random.default_rng()`)
- `allow_indeterminate::Bool=false`: allow simulation when `!is_determined(sol)` (default throws `DSGESolveError`)
"""
function simulate(sol::DSGESolution{T}, T_periods::Int;
                  shock_draws::Union{Nothing,AbstractMatrix}=nothing,
                  seed::Union{Nothing,Integer}=nothing,
                  rng=Random.default_rng(),
                  allow_indeterminate::Bool=false) where {T<:AbstractFloat}
    _check_dsge_sol_determinacy(sol, "simulate", allow_indeterminate)
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(sol)
    n_e = nshocks(sol)
    y_ss = sol.spec.steady_state

    # Draw or use provided shocks
    if shock_draws !== nothing
        size(shock_draws) == (T_periods, n_e) || throw(DimensionMismatch(
            "simulate: shock_draws has size $(size(shock_draws)), expected ($T_periods, $n_e) — supply a T_periods × n_shocks matrix."))
        e = T.(shock_draws)
    else
        e = randn(rng, T, T_periods, n_e)
    end

    # Simulate deviations from steady state
    dev = zeros(T, T_periods, n)
    for t in 1:T_periods
        y_prev = t == 1 ? zeros(T, n) : dev[t-1, :]
        dev[t, :] = sol.G1 * y_prev + sol.impact * e[t, :] + sol.C_sol
    end

    # Return levels (steady state + deviations)
    levels = dev .+ y_ss'

    # Filter to original variables if augmented
    if sol.spec.augmented
        orig_idx = _original_var_indices(sol.spec)
        return levels[:, orig_idx]
    end

    return levels
end

"""
    irf(sol::DSGESolution{T}, horizon::Int; kwargs...) -> ImpulseResponse{T}

Compute analytical impulse responses from a solved DSGE model.

At horizon h for shock j: `Phi_h[:,j] = G1^(h-1) * impact[:,j]`.

Returns an `ImpulseResponse{T}` compatible with `plot_result()`.

# Arguments
- `sol`: solved DSGE model
- `horizon`: number of IRF periods

# Keyword Arguments
- `ci_method::Symbol=:none`: confidence interval option (only `:none` is supported for analytical DSGE IRFs; other values throw `ArgumentError`).
- `allow_indeterminate::Bool=false`: allow evaluating impulse responses on non-unique or non-existent (`eu != [1, 1]`) linear solutions rather than throwing `SpecificationError`
"""
function irf(sol::DSGESolution{T}, horizon::Int;
             ci_method::Symbol=:none,
             allow_indeterminate::Bool=false, kwargs...) where {T<:AbstractFloat}
    validate_option(ci_method, "ci_method", (:none,))
    _check_dsge_sol_determinacy(sol, "irf", allow_indeterminate)
    n = nvars(sol)
    n_e = nshocks(sol)

    # Analytical IRFs: Phi_h = G1^(h-1) * impact
    point_irf = zeros(T, horizon, n, n_e)
    G1_power = Matrix{T}(I, n, n)

    for h in 1:horizon
        for j in 1:n_e
            point_irf[h, :, j] = G1_power * sol.impact[:, j]
        end
        G1_power = G1_power * sol.G1
    end

    # Filter to original variables if augmented
    if sol.spec.augmented
        orig_idx = _original_var_indices(sol.spec)
        point_irf = point_irf[:, orig_idx, :]
        var_names = [string(s) for s in sol.spec.original_endog]
        n_out = length(orig_idx)
    else
        var_names = sol.spec.varnames
        n_out = n
    end
    shock_names = [string(s) for s in sol.spec.exog]

    ci_lower = zeros(T, horizon, n_out, n_e)
    ci_upper = zeros(T, horizon, n_out, n_e)

    ImpulseResponse{T}(point_irf, ci_lower, ci_upper, horizon,
                        var_names, shock_names, ci_method)
end

"""
    _fevd_accumulate(ir) -> (decomp, props)

Cumulative IRF-based forecast-error variance decomposition.
`decomp[i,j,h]` is the contribution of shock `j` to variable `i` through
horizon `h`; `props` is the row-normalized share.

A single-shock row whose total contribution is zero (identically-zero IRF)
is assigned proportion 1.0 so the shares still sum to one.
"""
function _fevd_accumulate(ir::ImpulseResponse{T}) where {T<:AbstractFloat}
    n_vars = length(ir.variables)
    n_e = length(ir.shocks)
    H = ir.horizon
    decomp = zeros(T, n_vars, n_e, H)
    props  = zeros(T, n_vars, n_e, H)
    @inbounds for h in 1:H
        for i in 1:n_vars
            total = zero(T)
            for j in 1:n_e
                prev = h == 1 ? zero(T) : decomp[i, j, h-1]
                decomp[i, j, h] = prev + ir.values[h, i, j]^2
                total += decomp[i, j, h]
            end
            if total > 0
                props[i, :, h] = decomp[i, :, h] ./ total
            elseif n_e == 1
                props[i, 1, h] = one(T)
            end
        end
    end
    return decomp, props
end

"""
    fevd(sol::DSGESolution{T}, horizon::Int; allow_indeterminate::Bool=false) -> FEVD{T}

Compute forecast error variance decomposition from a solved DSGE model.

Uses the analytical IRFs from the solution to compute the proportion of
h-step forecast error variance attributable to each structural shock.

# Keyword Arguments
- `allow_indeterminate::Bool=false`: allow evaluating FEVDs on non-unique or non-existent (`eu != [1, 1]`) linear solutions rather than throwing `SpecificationError`.

Returns a `FEVD{T}` compatible with `plot_result()`.
"""
function fevd(sol::DSGESolution{T}, horizon::Int;
              allow_indeterminate::Bool=false) where {T<:AbstractFloat}
    _check_dsge_sol_determinacy(sol, "fevd", allow_indeterminate)
    irf_result = irf(sol, horizon; allow_indeterminate=allow_indeterminate)
    n_vars = length(irf_result.variables)
    n_e = nshocks(sol)

    # Compute FEVD directly — _compute_fevd assumes n_vars == n_shocks
    decomp = zeros(T, n_vars, n_e, horizon)
    props  = zeros(T, n_vars, n_e, horizon)

    @inbounds for h in 1:horizon
        for i in 1:n_vars
            total = zero(T)
            for j in 1:n_e
                prev = h == 1 ? zero(T) : decomp[i, j, h-1]
                decomp[i, j, h] = prev + irf_result.values[h, i, j]^2
                total += decomp[i, j, h]
            end
            total > 0 && (props[i, :, h] = decomp[i, :, h] ./ total)
        end
    end

    var_names = irf_result.variables
    shock_names = irf_result.shocks

    FEVD{T}(decomp, props, var_names, shock_names)
end

# =============================================================================
# ProjectionSolution simulation and IRF (#1061)
# =============================================================================

# Exogenous-state transition matrices for post-shock VFI state spaces `(k_{t-1}, a_t)`.
function _vfi_exog_transition(sol::ProjectionSolution{T}) where {T<:AbstractFloat}
    part = _partition_state_indices(sol.spec, sol.linear, sol.state_indices)
    if isempty(part.exog_idx)
        return part, zeros(T, 0, 0)
    end
    G0_sub = sol.linear.Gamma0[part.exog_eq_idx, part.exog_idx]
    G1_sub = sol.linear.Gamma1[part.exog_eq_idx, part.exog_idx]
    Phi_exog = Matrix{T}(G0_sub \ G1_sub)
    return part, Phi_exog
end

"""
    simulate(sol::ProjectionSolution{T}, T_periods::Int; kwargs...) -> Matrix{T}

Simulate using the global policy function from a projection, PFI, or VFI solution.
Returns `T_periods x n_vars` matrix of levels.

For `:projection` and `:pfi` solutions (whose policy represents the zero-shock lagged-state
map `g(x_{t-1})`), applies `y_t = g(x_{t-1}) + impact * e_t` at every period `t = 1..T_periods`,
matching `simulate(::DSGESolution)` exactly on linear models (including i.i.d. `ρ = 0` shocks).
For `:vfi` solutions (post-shock `(k_{t-1}, a_t)` state space), propagates predetermined
endogenous states directly from `y_t` and exogenous states via their Markov law of motion.

# Arguments
- `sol`: projection, PFI, or VFI solution
- `T_periods`: number of periods to simulate

# Keyword Arguments
- `shock_draws`: `T_periods x n_shocks` matrix of pre-drawn shocks (default: `nothing`, draws from N(0,1))
- `rng`: random number generator (default: `Random.default_rng()`)
"""
function simulate(sol::ProjectionSolution{T}, T_periods::Int;
                  shock_draws::Union{Nothing,AbstractMatrix}=nothing,
                  seed::Union{Nothing,Integer}=nothing,
                  rng=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(sol)
    n_eps = nshocks(sol)
    nx = nstates(sol)
    ss = sol.steady_state
    state_idx = sol.state_indices
    bounds = sol.state_bounds

    if shock_draws !== nothing
        size(shock_draws) == (T_periods, n_eps) || throw(DimensionMismatch(
            "simulate: shock_draws has size $(size(shock_draws)), expected ($T_periods, $n_eps) — supply a T_periods × n_shocks matrix."))
        e = T.(shock_draws)
    else
        e = randn(rng, T, T_periods, n_eps)
    end

    levels = zeros(T, T_periods, n)
    impact = sol.impact
    warned = Ref(false)

    if sol.method === :vfi
        part, Phi_exog = _vfi_exog_transition(sol)
        x_state = copy(ss[state_idx])
        if !isempty(part.exog_pos)
            # Period-1 exogenous state incorporates e[1, :]; predetermined capital stays at k_ss
            if T_periods >= 1
                @inbounds for (r, ii) in enumerate(part.exog_pos)
                    si = part.exog_idx[r]
                    val = ss[si]
                    for k in 1:n_eps
                        val += impact[si, k] * e[1, k]
                    end
                    x_state[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                end
            end
            n_ex = length(part.exog_pos)
            ex_dev = Vector{T}(undef, n_ex)
            x_next = Vector{T}(undef, nx)
            for t in 1:T_periods
                y_t = _evaluate_policy(sol, x_state, warned)
                @inbounds for i in 1:n
                    levels[t, i] = y_t[i]
                end
                if t < T_periods
                    @inbounds for (r, ii) in enumerate(part.endo_pos)
                        x_next[ii] = clamp(y_t[part.endo_idx[r]], bounds[ii, 1], bounds[ii, 2])
                    end
                    @inbounds for r in 1:n_ex
                        ex_dev[r] = x_state[part.exog_pos[r]] - ss[part.exog_idx[r]]
                    end
                    @inbounds for r in 1:n_ex
                        ii = part.exog_pos[r]
                        si = part.exog_idx[r]
                        val = ss[si]
                        for c in 1:n_ex
                            val += Phi_exog[r, c] * ex_dev[c]
                        end
                        for k in 1:n_eps
                            val += impact[si, k] * e[t + 1, k]
                        end
                        x_next[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                    end
                    copyto!(x_state, x_next)
                end
            end
        else
            for t in 1:T_periods
                y_t = _evaluate_policy(sol, x_state, warned)
                @inbounds for i in 1:n
                    levels[t, i] = y_t[i]
                end
                @inbounds for (ii, si) in enumerate(state_idx)
                    val = y_t[si]
                    for k in 1:n_eps
                        val += impact[si, k] * e[t, k]
                    end
                    x_state[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                end
            end
        end
        if sol.spec.augmented
            orig_idx = _original_var_indices(sol.spec)
            return levels[:, orig_idx]
        end
        return levels
    end

    # :projection / :pfi — zero-shock lagged-state policy y_t = g(x_{t-1}) + impact * e_t (#1061)
    x_state = copy(ss[state_idx])
    for t in 1:T_periods
        y_t = _evaluate_policy(sol, x_state, warned)
        @inbounds for i in 1:n
            val = y_t[i]
            for k in 1:n_eps
                val += impact[i, k] * e[t, k]
            end
            y_t[i] = val
            levels[t, i] = val
        end
        @inbounds for (ii, si) in enumerate(state_idx)
            x_state[ii] = clamp(y_t[si], bounds[ii, 1], bounds[ii, 2])
        end
    end

    if sol.spec.augmented
        orig_idx = _original_var_indices(sol.spec)
        return levels[:, orig_idx]
    end
    return levels
end

"""
    irf(sol::ProjectionSolution{T}, horizon::Int; kwargs...) -> ImpulseResponse{T}

Generalized IRF (Koop-Pesaran-Potter). For each shock and replication, draw a SHARED future
shock path `e[2:horizon, :]` and simulate a baseline path (`e[1, :] = 0`) and an impulse-shocked
path (`e[1, j] = shock_size`) over it, so horizon `h = 1` is deterministic and matches the
exact contemporaneous impact `impact[:, j] * shock_size` on linear models (including `ρ = 0`).
Averaging over `n_sim` replications gives the GIRF; for a linear policy the shared
future shocks cancel identically and the GIRF reduces to the analytical `DSGESolution` IRF.

# Arguments
- `sol`: projection, PFI, or VFI solution
- `horizon`: number of IRF periods

# Keyword Arguments
- `n_sim::Int=500`: number of GIRF replications to average
- `shock_size::Real=1.0`: impulse size in standard deviations
- `ci_method::Symbol=:none`: confidence interval option (only `:none` is supported for projection GIRFs; other values throw `ArgumentError`).
- `rng`: random number generator; results are reproducible for a fixed `rng`
"""
function irf(sol::ProjectionSolution{T}, horizon::Int;
             n_sim::Int=500, shock_size::Real=1.0,
             ci_method::Symbol=:none, rng=Random.default_rng(),
             seed::Union{Integer,Nothing}=nothing, kwargs...) where {T<:AbstractFloat}
    validate_option(ci_method, "ci_method", (:none,))
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(sol)
    n_eps = nshocks(sol)
    nx = nstates(sol)
    ss = sol.steady_state
    state_idx = sol.state_indices
    bounds = sol.state_bounds
    impact = sol.impact

    point_irf = zeros(T, horizon, n, n_eps)
    base_seed = rand(rng, UInt64)          # one entropy draw ⇒ reproducible per (shock, rep)
    warned = Threads.Atomic{Bool}(false)
    shock_size_T = T(shock_size)

    if sol.method === :vfi
        part, Phi_exog = _vfi_exog_transition(sol)
        has_exog = !isempty(part.exog_pos)
        n_ex = length(part.exog_pos)

        function _girf_path_vfi(x0::Vector{T}, e_mat::Matrix{T}, local_warned)
            x = copy(x0)
            path = zeros(T, horizon, n)
            ex_dev = Vector{T}(undef, n_ex)
            x_next = Vector{T}(undef, nx)
            for t in 1:horizon
                y = _evaluate_policy(sol, x, local_warned)
                @inbounds for i in 1:n
                    path[t, i] = y[i]
                end
                if t < horizon
                    if has_exog
                        @inbounds for (r, ii) in enumerate(part.endo_pos)
                            x_next[ii] = clamp(y[part.endo_idx[r]], bounds[ii, 1], bounds[ii, 2])
                        end
                        @inbounds for r in 1:n_ex
                            ex_dev[r] = x[part.exog_pos[r]] - ss[part.exog_idx[r]]
                        end
                        @inbounds for r in 1:n_ex
                            ii = part.exog_pos[r]
                            si = part.exog_idx[r]
                            val = ss[si]
                            for c in 1:n_ex
                                val += Phi_exog[r, c] * ex_dev[c]
                            end
                            for k in 1:n_eps
                                val += impact[si, k] * e_mat[t + 1, k]
                            end
                            x_next[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                        end
                        copyto!(x, x_next)
                    else
                        @inbounds for (ii, si) in enumerate(state_idx)
                            val = y[si]
                            for k in 1:n_eps
                                val += impact[si, k] * e_mat[t + 1, k]
                            end
                            x[ii] = clamp(val, bounds[ii, 1], bounds[ii, 2])
                        end
                    end
                end
            end
            return path
        end

        for j in 1:n_eps
            diffs = Vector{Matrix{T}}(undef, n_sim)
            x_base0 = copy(ss[state_idx])
            x_shock0 = copy(ss[state_idx])
            if has_exog
                @inbounds for (r, ii) in enumerate(part.exog_pos)
                    si = part.exog_idx[r]
                    x_shock0[ii] = clamp(x_shock0[ii] + impact[si, j] * shock_size_T,
                                         bounds[ii, 1], bounds[ii, 2])
                end
            else
                @inbounds for (ii, si) in enumerate(state_idx)
                    x_shock0[ii] = clamp(x_shock0[ii] + impact[si, j] * shock_size_T,
                                         bounds[ii, 1], bounds[ii, 2])
                end
            end
            let j = j, x_base0 = x_base0, x_shock0 = x_shock0, diffs = diffs,
                base_seed = base_seed, horizon = horizon, n_eps = n_eps,
                warned = warned, _girf_path_vfi = _girf_path_vfi
                _parallel_for(n_sim) do s
                    rep_rng = Random.Xoshiro(hash((j, s, base_seed)))
                    e = randn(rep_rng, T, horizon, n_eps)
                    horizon >= 1 && (e[1, :] .= zero(T))
                    diffs[s] = _girf_path_vfi(x_shock0, e, warned) .- _girf_path_vfi(x_base0, e, warned)
                end
            end
            irf_sum = zeros(T, horizon, n)
            for s in 1:n_sim
                irf_sum .+= diffs[s]
            end
            point_irf[:, :, j] = irf_sum ./ n_sim
        end
    else
        # :projection / :pfi — y_t = g(x_{t-1}) + impact * e_t; deterministic impact at t = 1 (#1061)
        function _girf_path_proj(e_mat::Matrix{T}, local_warned)
            x = copy(ss[state_idx])
            path = zeros(T, horizon, n)
            for t in 1:horizon
                y = _evaluate_policy(sol, x, local_warned)
                @inbounds for i in 1:n
                    val = y[i]
                    for k in 1:n_eps
                        val += impact[i, k] * e_mat[t, k]
                    end
                    y[i] = val
                    path[t, i] = val
                end
                @inbounds for (ii, si) in enumerate(state_idx)
                    x[ii] = clamp(y[si], bounds[ii, 1], bounds[ii, 2])
                end
            end
            return path
        end

        for j in 1:n_eps
            diffs = Vector{Matrix{T}}(undef, n_sim)
            let j = j, diffs = diffs, base_seed = base_seed, horizon = horizon,
                n_eps = n_eps, shock_size_T = shock_size_T, warned = warned,
                _girf_path_proj = _girf_path_proj
                _parallel_for(n_sim) do s
                    rep_rng = Random.Xoshiro(hash((j, s, base_seed)))
                    e_base = randn(rep_rng, T, horizon, n_eps)
                    if horizon >= 1
                        e_base[1, :] .= zero(T)   # h = 1 deterministic (no random shock at t = 1)
                    end
                    e_shock = copy(e_base)
                    if horizon >= 1
                        e_shock[1, j] += shock_size_T
                    end
                    diffs[s] = _girf_path_proj(e_shock, warned) .- _girf_path_proj(e_base, warned)
                end
            end
            irf_sum = zeros(T, horizon, n)
            for s in 1:n_sim
                irf_sum .+= diffs[s]
            end
            point_irf[:, :, j] = irf_sum ./ n_sim
        end
    end

    if sol.spec.augmented
        orig_idx = _original_var_indices(sol.spec)
        point_irf = point_irf[:, orig_idx, :]
        var_names = [string(s) for s in sol.spec.original_endog]
        n_out = length(orig_idx)
    else
        var_names = sol.spec.varnames
        n_out = n
    end
    shock_names = [string(s) for s in sol.spec.exog]
    ci_lower = zeros(T, horizon, n_out, n_eps)
    ci_upper = zeros(T, horizon, n_out, n_eps)

    ImpulseResponse{T}(point_irf, ci_lower, ci_upper, horizon,
                        var_names, shock_names, ci_method)
end

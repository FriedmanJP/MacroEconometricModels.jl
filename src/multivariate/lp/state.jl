# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
State-dependent LP (Auerbach & Gorodnichenko 2013).
"""


"""
    logistic_transition(z::AbstractVector{T}, gamma::T, c::T) -> Vector{T}

Logistic transition function, increasing in `z` (Auerbach–Gorodnichenko convention):
F(z) = 1 / (1 + exp(-γ(z - c))). F → 1 for high states (expansion), F → 0 for low states
(recession), and F(c) = 0.5. The F-weighted regressor block is therefore the expansion
regime and the (1 - F)-weighted block the recession regime.
"""
logistic_transition(z::AbstractVector{T}, gamma::Real, c::Real) where {T<:AbstractFloat} =
    @. one(T) / (one(T) + exp(-T(gamma) * (z - T(c))))

logistic_transition(z::T, gamma::Real, c::Real) where {T<:AbstractFloat} =
    one(T) / (one(T) + exp(-T(gamma) * (z - T(c))))

"""
    exponential_transition(z::AbstractVector{T}, gamma::T, c::T) -> Vector{T}

Evaluate the symmetric exponential smooth transition function
``F(z) = 1 - \\exp(-\\gamma (z - c)^2)`` elementwise over state vector `z`.

# Arguments
- `z::AbstractVector{T}`: State variable series.
- `gamma::T`: Positive smoothness parameter controlling transition steepness.
- `c::T`: Center threshold value.

# Returns
- `Vector{T}`: Transition weights in `[0, 1)`.
"""
exponential_transition(z::AbstractVector{T}, gamma::Real, c::Real) where {T<:AbstractFloat} =
    @. 1 - exp(-T(gamma) * (z - T(c))^2)

"""
    indicator_transition(z::AbstractVector{T}, c::T) -> Vector{T}

Evaluate the sharp threshold indicator transition function ``F(z_t) = \\mathbf{1}(z_t \\ge c)``
elementwise over state vector `z`.

# Arguments
- `z::AbstractVector{T}`: State variable series.
- `c::T`: Threshold cutoff value.

# Returns
- `Vector{T}`: Binary transition weights (`0` or `1`) of element type `T`.
"""
indicator_transition(z::AbstractVector{T}, c::Real) where {T<:AbstractFloat} = T.(z .>= T(c))

"""
    _state_lp_transition_ssr(state_var, Y, shock_var, gamma, c; lags=4) -> T

Sum of squared residuals of the horizon-0 state-dependent LP fit for a candidate transition
`(gamma, c)`. Mirrors the two-regime interacted design built in [`estimate_state_lp`](@ref):
`Y[t, :]` is regressed on an expansion block weighted by `F(z; gamma, c)` and a recession
block weighted by `1 - F`, each carrying `[1, shock_t, lagged Y]`. This is the objective that
[`estimate_transition_params`](@ref) minimizes over `(gamma, c)`. Exposing it makes the
transition estimation genuinely data-driven — the previous inline objective reduced to
`(1 - F)*shock + F*shock ≡ shock`, i.e. constant in `(gamma, c)` up to floating-point noise.
"""
function _state_lp_transition_ssr(state_var::AbstractVector{T}, Y::AbstractMatrix{T},
                                  shock_var::Int, gamma::T, c::T;
                                  lags::Int=4) where {T<:AbstractFloat}
    F = logistic_transition(state_var, gamma, c)
    T_obs, n = size(Y)
    t_start = max(lags + 1, 2)   # predetermined weight F(z_{t-1}) needs t-1 >= 1
    t_end = T_obs
    t_end < t_start && return T(Inf)
    T_h = t_end - t_start + 1
    k_per_regime = 2 + n * lags
    k_total = 2 * k_per_regime
    X = Matrix{T}(undef, T_h, k_total)
    Ymat = Matrix{T}(undef, T_h, n)
    @inbounds for (i, t) in enumerate(t_start:t_end)
        F_t = F[t - 1]                     # predetermined state weight (Auerbach–Gorodnichenko)
        X[i, 1] = F_t
        X[i, 2] = F_t * Y[t, shock_var]
        col = 3
        for lag in 1:lags, var in 1:n
            X[i, col] = F_t * Y[t - lag, var]
            col += 1
        end
        X[i, k_per_regime + 1] = one(T) - F_t
        X[i, k_per_regime + 2] = (one(T) - F_t) * Y[t, shock_var]
        col = k_per_regime + 3
        for lag in 1:lags, var in 1:n
            X[i, col] = (one(T) - F_t) * Y[t - lag, var]
            col += 1
        end
        for var in 1:n
            Ymat[i, var] = Y[t, var]
        end
    end
    B = _equilibrated_gram_inv(X' * X) * (X' * Ymat)
    resid = Ymat - X * B
    # The shock variable's own horizon-0 equation is fit mechanically — its two regime columns
    # sum to Y[t, shock_var] for any (gamma, c) — so it carries no information about the
    # transition. Exclude it and normalize each remaining equation by its sample variance so
    # transition estimation is invariant to variable unit rescaling.
    ssr = zero(T)
    for v in 1:n
        v == shock_var && continue
        v_scale = var(@view Ymat[:, v])
        inv_scale = v_scale > eps(T) ? inv(v_scale) : one(T)
        col_ssr = zero(T)
        for i in 1:T_h
            col_ssr += abs2(resid[i, v])
        end
        ssr += col_ssr * inv_scale
    end
    ssr
end

function _resolve_state_threshold(state_var::AbstractVector{T}, threshold::Union{Real,Symbol}) where {T<:AbstractFloat}
    if threshold isa Symbol
        threshold === :median && return T(median(state_var))
        threshold === :mean && return T(mean(state_var))
        throw(ArgumentError(
            "unknown threshold :$threshold — choose :estimate, :median, :mean, or a finite numeric scalar."))
    end
    isfinite(threshold) || throw(ArgumentError(
        "threshold must be finite, got threshold=$threshold."))
    return T(threshold)
end

"""
    estimate_transition_params(Y::AbstractMatrix{T}, shock_var::Int,
                               state_var::AbstractVector{T}; method::Symbol=:nlls,
                               gamma_init::Real=T(1.5), lags::Int=4,
                               c_init::Union{Real,Symbol}=:median,
                               fix_gamma::Union{Nothing,Real}=nothing,
                               fix_c::Union{Nothing,Real}=nothing) -> NamedTuple

Estimate smooth transition parameters ``(\\gamma, c)`` by minimizing the horizon-0 state-dependent LP
SSR (`_state_lp_transition_ssr`) via `:nlls` (Nelder–Mead in 2D, Brent 1D when either `fix_gamma`
or `fix_c` is provided) or `:grid_search`. `lags` should match the lag order of the downstream
[`estimate_state_lp`](@ref) fit so the objective mirrors it.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix (`n >= 2`).
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `state_var::AbstractVector{T}`: Length-`T_obs` state indicator series.

# Keyword Arguments
- `method::Symbol=:nlls`: Optimization algorithm (`:nlls` or `:grid_search`).
- `gamma_init::Real=1.5`: Initial smoothness parameter value (`> 0`) for `:nlls`.
- `lags::Int=4`: Number of control lags matching the downstream state-dependent LP specification.
- `c_init::Union{Real,Symbol}=:median`: Initial threshold value (`:median`, `:mean`, or finite numeric scalar).
- `fix_gamma::Union{Nothing,Real}=nothing`: Hold `gamma` fixed and optimize only over `c`.
- `fix_c::Union{Nothing,Real}=nothing`: Hold `c` fixed and optimize only over `gamma`.

# Returns
- `NamedTuple`: `(gamma, c, F_values, convergence_info)` containing estimated transition parameters and weights.
"""
function estimate_transition_params(Y::AbstractMatrix{T}, shock_var::Int,
                                    state_var::AbstractVector{T}; method::Symbol=:nlls,
                                    gamma_init::Real=T(1.5), lags::Int=4,
                                    c_init::Union{Real,Symbol}=:median,
                                    fix_gamma::Union{Nothing,Real}=nothing,
                                    fix_c::Union{Nothing,Real}=nothing) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    _validate_data(state_var, "state_var")
    method in (:nlls, :grid_search) || throw(ArgumentError(
        "estimate_transition_params: unknown method :$method — choose :nlls or :grid_search."))
    T_obs, n = size(Y)
    length(state_var) == T_obs || throw(DimensionMismatch(
        "estimate_transition_params: state_var length ($(length(state_var))) must equal Y row count ($T_obs) — align state_var with Y."))
    1 <= shock_var <= n || throw(ArgumentError(
        "estimate_transition_params: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
    lags >= 0 || throw(ArgumentError(
        "estimate_transition_params: lags must be non-negative, got lags=$lags."))
    n == 1 && throw(ArgumentError(
        "estimate_transition_params: cannot identify the state-dependent transition (γ, c) from a " *
        "single series that is also the shock — its horizon-0 own response is fit mechanically for " *
        "any (γ, c). Pass fixed gamma/threshold to estimate_state_lp, or include a response " *
        "variable other than the shock."))

    g_init = T(gamma_init)
    (isfinite(g_init) && g_init > zero(T)) || throw(ArgumentError(
        "estimate_transition_params: gamma_init must be finite and positive, got gamma_init=$gamma_init."))
    c0 = _resolve_state_threshold(state_var, c_init)

    if fix_gamma !== nothing
        fg = T(fix_gamma)
        (isfinite(fg) && fg > zero(T)) || throw(ArgumentError(
            "estimate_transition_params: fix_gamma must be finite and positive, got $fix_gamma."))
    end
    if fix_c !== nothing
        isfinite(fix_c) || throw(ArgumentError(
            "estimate_transition_params: fix_c must be finite, got $fix_c."))
    end

    compute_ssr(gamma, c) = _state_lp_transition_ssr(state_var, Y, shock_var, gamma, c; lags=lags)

    # Scale-aware γ domain so decimal or basis-point state variables are never clipped out
    s_z = std(state_var)
    g_lo = s_z > eps(T) ? min(T(0.01), T(0.01) / s_z) : T(0.01)
    g_hi = s_z > eps(T) ? max(T(200.0), T(200.0) / s_z) : T(200.0)
    c_lo = T(quantile(state_var, 0.05))
    c_hi = T(quantile(state_var, 0.95))

    if method == :grid_search
        gamma_grid = if fix_gamma !== nothing
            T[T(fix_gamma)]
        elseif s_z > eps(T)
            g_grid_lo = max(g_lo, T(0.1) / s_z)
            g_grid_hi = min(g_hi, T(10.0) / s_z)
            exp.(range(log(g_grid_lo), log(g_grid_hi); length=20))
        else
            T.(range(T(0.5), T(5.0); length=20))
        end
        c_grid = fix_c !== nothing ? T[T(fix_c)] : T.(quantile(state_var, range(0.1, 0.9, length=20)))

        best_gamma, best_c, best_ssr = first(gamma_grid), first(c_grid), T(Inf)
        for gamma in gamma_grid, c in c_grid
            ssr = compute_ssr(gamma, c)
            if ssr < best_ssr
                best_ssr, best_gamma, best_c = ssr, gamma, c
            end
        end
        return (gamma=best_gamma, c=best_c, F_values=logistic_transition(state_var, best_gamma, best_c),
                convergence_info=(method=:grid_search, ssr=best_ssr))
    end

    # :nlls — 1D Brent when one parameter is held fixed; 2D Nelder–Mead when both are free
    if fix_c !== nothing && fix_gamma === nothing
        c_fixed = T(fix_c)
        res1 = _minimize_1d(lr -> compute_ssr(exp(lr), c_fixed), log(g_lo), log(g_hi); iterations=500)
        res1.converged || _warn_nonconvergence("estimate_transition_params", res1.iterations, 500)
        gamma_opt = exp(res1.minimizer)
        return (gamma=gamma_opt, c=c_fixed, F_values=logistic_transition(state_var, gamma_opt, c_fixed),
                convergence_info=(method=:nlls, iterations=res1.iterations, converged=res1.converged))
    elseif fix_gamma !== nothing && fix_c === nothing
        g_fixed = T(fix_gamma)
        if c_hi <= c_lo + eps(T)
            return (gamma=g_fixed, c=c_lo, F_values=logistic_transition(state_var, g_fixed, c_lo),
                    convergence_info=(method=:nlls, iterations=0, converged=true))
        end
        res1 = _minimize_1d(c -> compute_ssr(g_fixed, c), c_lo, c_hi; iterations=500)
        res1.converged || _warn_nonconvergence("estimate_transition_params", res1.iterations, 500)
        c_opt = res1.minimizer
        return (gamma=g_fixed, c=c_opt, F_values=logistic_transition(state_var, g_fixed, c_opt),
                convergence_info=(method=:nlls, iterations=res1.iterations, converged=res1.converged))
    elseif fix_gamma !== nothing && fix_c !== nothing
        g_fixed, c_fixed = T(fix_gamma), T(fix_c)
        return (gamma=g_fixed, c=c_fixed, F_values=logistic_transition(state_var, g_fixed, c_fixed),
                convergence_info=(method=:nlls, iterations=0, converged=true))
    end

    # 2D Nelder–Mead over unconstrained (log(γ), logit((c - c_lo)/(c_hi - c_lo)))
    if c_hi <= c_lo + eps(T)
        res1 = _minimize_1d(lr -> compute_ssr(exp(lr), c_lo), log(g_lo), log(g_hi); iterations=500)
        gamma_opt = exp(res1.minimizer)
        return (gamma=gamma_opt, c=c_lo, F_values=logistic_transition(state_var, gamma_opt, c_lo),
                convergence_info=(method=:nlls, iterations=res1.iterations, converged=res1.converged))
    end

    _sigmoid(x) = one(T) / (one(T) + exp(-x))
    margin = T(1e-3) * (c_hi - c_lo)
    c0_safe = clamp(c0, c_lo + margin, c_hi - margin)
    g0_safe = clamp(g_init, g_lo * T(1.01), g_hi * T(0.99))
    gamma_to_raw(g) = log(g)
    c_to_raw(c) = log((c - c_lo) / (c_hi - c))
    raw_to_gamma(r) = exp(r)
    raw_to_c(r) = c_lo + (c_hi - c_lo) * _sigmoid(r)

    function obj(x)
        g = raw_to_gamma(x[1])
        c = raw_to_c(x[2])
        (g < g_lo || g > g_hi) && return T(Inf)
        compute_ssr(g, c)
    end

    x0 = T[gamma_to_raw(g0_safe), c_to_raw(c0_safe)]
    result = _minimize_unconstrained(obj, x0;
        method=:nelder_mead, f_reltol=default_abstol(T), iterations=500)
    converged = result.converged
    iters = result.iterations
    converged || _warn_nonconvergence("estimate_transition_params", iters, 500)
    gamma_opt = raw_to_gamma(result.minimizer[1])
    c_opt = raw_to_c(result.minimizer[2])

    (gamma=gamma_opt, c=c_opt, F_values=logistic_transition(state_var, gamma_opt, c_opt),
     convergence_info=(method=:nlls, iterations=iters, converged=converged))
end

function estimate_transition_params(Y::AbstractMatrix, shock_var::Int,
                                    state_var::AbstractVector; kwargs...)
    FP = float(promote_type(eltype(Y), eltype(state_var)))
    estimate_transition_params(Matrix{FP}(Y), shock_var, Vector{FP}(state_var); kwargs...)
end

"""
    estimate_state_lp(Y::AbstractMatrix{T}, shock_var::Int, state_var::AbstractVector{T},
                      horizon::Int; gamma::Union{T,Symbol}=:estimate,
                      threshold::Union{T,Symbol}=:estimate, lags::Int=4,
                      response_vars::Vector{Int}=collect(1:size(Y, 2)),
                      cov_type::Symbol=:newey_west, bandwidth::Int=0,
                      varnames::Vector{String}=["y1", ..., "yn"]) -> StateLPModel{T}

Estimate state-dependent Local Projections with smooth logistic regime transitions
(Auerbach & Gorodnichenko 2013), interacting all regressors with predetermined expansion
weights ``F(z_{t-1})`` and recession weights ``1 - F(z_{t-1})``.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix.
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `state_var::AbstractVector{T}`: Length-`T_obs` state indicator series `z_t`.
- `horizon::Int`: Maximum impulse response horizon (`h = 0, ..., horizon`).

# Keyword Arguments
- `gamma::Union{T,Symbol}=:estimate`: Smoothness parameter `γ > 0`, or `:estimate` to optimize via [`estimate_transition_params`](@ref).
- `threshold::Union{T,Symbol}=:estimate`: Transition threshold `c`, `:median`, `:mean`, or `:estimate`.
- `lags::Int=4`: Number of control lags per regime.
- `response_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of response variables.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator (`:newey_west`, `:white`, or `:driscoll_kraay`).
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects horizon-aware automatic bandwidth).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Names for the columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `StateLPModel{T}`: Estimated two-regime local projection model with expansion, recession, and difference covariance matrices.
"""
function estimate_state_lp(Y::AbstractMatrix{T}, shock_var::Int, state_var::AbstractVector{T},
                           horizon::Int; gamma::Union{Real,Symbol}=:estimate,
                           threshold::Union{Real,Symbol}=:estimate,
                           lags::Int=4, response_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                           cov_type::Symbol=:newey_west, bandwidth::Int=0,
                           varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                           dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    _validate_data(state_var, "state_var")
    resp_vec = collect(Int, response_vars)
    vnames_vec = String.(collect(varnames))
    T_obs, n = size(Y)
    length(state_var) == T_obs || throw(DimensionMismatch(
        "estimate_state_lp: state_var length ($(length(state_var))) must equal Y row count (T_obs=$T_obs) — align state_var with Y."))
    1 <= shock_var <= n || throw(ArgumentError(
        "estimate_state_lp: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
    all(1 .<= resp_vec .<= n) || throw(ArgumentError(
        "estimate_state_lp: response_vars=$resp_vec contains indices outside 1:$n — pass indices within 1:$n."))
    horizon >= 0 || throw(ArgumentError(
        "estimate_state_lp: horizon must be non-negative, got horizon=$horizon."))
    lags >= 0 || throw(ArgumentError(
        "estimate_state_lp: lags must be non-negative, got lags=$lags."))
    k_total_req = 2 * (2 + n * lags)
    T_eff_H = (T_obs - horizon) - max(lags + 1, 2) + 1
    T_eff_H > k_total_req || throw(SpecificationError(
        "estimate_state_lp: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with lags=$lags, k_total=$k_total_req) — need T_eff > $k_total_req; reduce horizon/lags or supply more observations.";
        context="estimate_state_lp"))

    if gamma isa Symbol
        gamma === :estimate || throw(ArgumentError(
            "estimate_state_lp: unknown gamma :$gamma — choose :estimate or a positive numeric scalar."))
    else
        (isfinite(gamma) && gamma > 0) || throw(ArgumentError(
            "estimate_state_lp: gamma must be finite and positive, got gamma=$gamma."))
    end

    # Estimate or preserve fixed transition parameters (never overwrite a fixed threshold or gamma)
    gamma_val, c_val, F_values = if gamma === :estimate && threshold === :estimate
        res = estimate_transition_params(Y, shock_var, state_var; lags=lags, c_init=:median)
        (res.gamma, res.c, res.F_values)
    elseif gamma === :estimate
        c_fixed = _resolve_state_threshold(state_var, threshold)
        res = estimate_transition_params(Y, shock_var, state_var; lags=lags, fix_c=c_fixed)
        (res.gamma, c_fixed, logistic_transition(state_var, res.gamma, c_fixed))
    elseif threshold === :estimate
        g_fixed = T(gamma)
        res = estimate_transition_params(Y, shock_var, state_var; lags=lags, fix_gamma=g_fixed)
        (g_fixed, res.c, logistic_transition(state_var, g_fixed, res.c))
    else
        g_fixed = T(gamma)
        c_fixed = _resolve_state_threshold(state_var, threshold)
        (g_fixed, c_fixed, logistic_transition(state_var, g_fixed, c_fixed))
    end

    state_transition = StateTransition(state_var, gamma_val, c_val, :logistic)
    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)
    n_response = length(resp_vec)

    B_expansion = Vector{Matrix{T}}(undef, horizon + 1)
    B_recession = Vector{Matrix{T}}(undef, horizon + 1)
    residuals_store = Vector{Matrix{T}}(undef, horizon + 1)
    vcov_expansion = Vector{Matrix{T}}(undef, horizon + 1)
    vcov_recession = Vector{Matrix{T}}(undef, horizon + 1)
    vcov_diff = Vector{Matrix{T}}(undef, horizon + 1)
    T_eff = Vector{Int}(undef, horizon + 1)

    k_per_regime = 2 + n * lags

    for h in 0:horizon
        t_start, t_end = compute_horizon_bounds(T_obs, h, lags)
        t_start = max(t_start, 2)  # predetermined weight F(z_{t-1}) needs t-1 >= 1 (guards lags=0)
        T_h = t_end - t_start + 1
        T_eff[h + 1] = T_h

        Y_h = build_response_matrix(Y, h, t_start, t_end, resp_vec)

        # Build state-dependent regressor matrix
        k_total = 2 * k_per_regime
        X_h = Matrix{T}(undef, T_h, k_total)

        @inbounds for (i, t) in enumerate(t_start:t_end)
            F_t = F_values[t - 1]  # predetermined state weight (Auerbach–Gorodnichenko)

            # Expansion regime (F_t)
            X_h[i, 1] = F_t
            X_h[i, 2] = F_t * Y[t, shock_var]
            col = 3
            for lag in 1:lags, var in 1:n
                X_h[i, col] = F_t * Y[t - lag, var]
                col += 1
            end

            # Recession regime (1 - F_t)
            X_h[i, k_per_regime + 1] = 1 - F_t
            X_h[i, k_per_regime + 2] = (1 - F_t) * Y[t, shock_var]
            col = k_per_regime + 3
            for lag in 1:lags, var in 1:n
                X_h[i, col] = (1 - F_t) * Y[t - lag, var]
                col += 1
            end
        end

        XtX_inv = _equilibrated_gram_inv(X_h' * X_h)
        B_h = XtX_inv * (X_h' * Y_h)
        U_h = Y_h - X_h * B_h

        B_expansion[h + 1] = B_h[1:k_per_regime, :]
        B_recession[h + 1] = B_h[(k_per_regime + 1):end, :]
        residuals_store[h + 1] = U_h

        V_h = _lp_robust_vcov(X_h, U_h, cov_estimator, h)

        # Extract regime-specific covariances
        V_exp = zeros(T, k_per_regime * n_response, k_per_regime * n_response)
        V_rec = zeros(T, k_per_regime * n_response, k_per_regime * n_response)
        V_df = zeros(T, k_per_regime * n_response, k_per_regime * n_response)

        for eq in 1:n_response
            eq_start = (eq - 1) * k_total
            exp_idx_full = (eq_start + 1):(eq_start + k_per_regime)
            rec_idx_full = (eq_start + k_per_regime + 1):(eq_start + k_total)
            local_idx = ((eq-1)*k_per_regime + 1):(eq*k_per_regime)

            V_ee = V_h[exp_idx_full, exp_idx_full]
            V_rr = V_h[rec_idx_full, rec_idx_full]
            V_er = V_h[exp_idx_full, rec_idx_full]
            V_df_eq = V_ee + V_rr - V_er - V_er'
            V_exp[local_idx, local_idx] .= (V_ee + V_ee') / 2
            V_rec[local_idx, local_idx] .= (V_rr + V_rr') / 2
            V_df[local_idx, local_idx] .= (V_df_eq + V_df_eq') / 2
        end

        vcov_expansion[h + 1] = V_exp
        vcov_recession[h + 1] = V_rec
        vcov_diff[h + 1] = V_df
    end

    dts = _coerce_model_dates(dates; len=T_obs)
    StateLPModel{T}(Matrix{T}(Y), shock_var, resp_vec, horizon, lags, state_transition,
                    B_expansion, B_recession, residuals_store, vcov_expansion, vcov_recession,
                    vcov_diff, T_eff, cov_estimator, vnames_vec, dts)
end

function estimate_state_lp(Y::AbstractMatrix, shock_var::Int, state_var::AbstractVector,
                           horizon::Int; kwargs...)
    FP = float(promote_type(eltype(Y), eltype(state_var)))
    estimate_state_lp(Matrix{FP}(Y), shock_var, Vector{FP}(state_var), horizon; kwargs...)
end

"""
    irf(model::StateLPModel{T}, horizon::Int=model.horizon; regime::Symbol=:both,
        conf_level::Real=DEFAULT_CI_MACRO) -> NamedTuple

Extract regime-specific and cross-regime difference impulse responses with confidence intervals
from an estimated [`StateLPModel`](@ref).

# Arguments
- `model::StateLPModel{T}`: Estimated state-dependent local projection model.
- `horizon::Int=model.horizon`: Maximum horizon to extract (`0 <= horizon <= model.horizon`).

# Keyword Arguments
- `regime::Symbol=:both`: Which regime summary to return (`:both`, `:expansion`, `:recession`, or `:difference`).
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal confidence level (default `0.68`).

# Returns
- `NamedTuple`: Regime impulse response values, confidence intervals, and standard errors.
"""
function irf(model::StateLPModel{T}, horizon::Int=model.horizon; regime::Symbol=:both,
             conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    validate_option(regime, "regime", (:both, :expansion, :recession, :difference))
    (0 <= horizon <= model.horizon) || throw(ArgumentError(
        "horizon must be in 0:$(model.horizon), got $horizon"))
    H = horizon
    n_response = length(model.response_vars)
    shock_coef_idx = 2
    k_per_regime = size(model.B_expansion[1], 1)

    irf_exp = Matrix{T}(undef, H + 1, n_response)
    irf_rec = Matrix{T}(undef, H + 1, n_response)
    se_exp = Matrix{T}(undef, H + 1, n_response)
    se_rec = Matrix{T}(undef, H + 1, n_response)
    se_diff = Matrix{T}(undef, H + 1, n_response)

    for h in 0:H
        for (j, _) in enumerate(model.response_vars)
            var_idx = (j - 1) * k_per_regime + shock_coef_idx
            irf_exp[h + 1, j] = model.B_expansion[h + 1][shock_coef_idx, j]
            irf_rec[h + 1, j] = model.B_recession[h + 1][shock_coef_idx, j]
            se_exp[h + 1, j] = sqrt(max(model.vcov_expansion[h + 1][var_idx, var_idx], zero(T)))
            se_rec[h + 1, j] = sqrt(max(model.vcov_recession[h + 1][var_idx, var_idx], zero(T)))
            se_diff[h + 1, j] = sqrt(max(model.vcov_diff[h + 1][var_idx, var_idx], zero(T)))
        end
    end

    z = T(_conf_z(lv))
    irf_diff = irf_exp .- irf_rec

    regime == :expansion && return (values=irf_exp, ci_lower=irf_exp .- z .* se_exp,
                                     ci_upper=irf_exp .+ z .* se_exp, se=se_exp,
                                     regime=:expansion, conf_level=T(conf_level))
    regime == :recession && return (values=irf_rec, ci_lower=irf_rec .- z .* se_rec,
                                     ci_upper=irf_rec .+ z .* se_rec, se=se_rec,
                                     regime=:recession, conf_level=T(conf_level))
    regime == :difference && return (values=irf_diff, ci_lower=irf_diff .- z .* se_diff,
                                      ci_upper=irf_diff .+ z .* se_diff, se=se_diff,
                                      regime=:difference, conf_level=T(conf_level))

    (expansion=(values=irf_exp, ci_lower=irf_exp .- z .* se_exp, ci_upper=irf_exp .+ z .* se_exp, se=se_exp),
     recession=(values=irf_rec, ci_lower=irf_rec .- z .* se_rec, ci_upper=irf_rec .+ z .* se_rec, se=se_rec),
     difference=(values=irf_diff, ci_lower=irf_diff .- z .* se_diff, ci_upper=irf_diff .+ z .* se_diff, se=se_diff),
     gamma=model.state.gamma, threshold=model.state.threshold, conf_level=T(conf_level))
end

"""Build interacted state-LP regressor matrix `X_h` at horizon `h` (mirrors `estimate_state_lp`)."""
function _build_state_lp_design(model::StateLPModel{T}, h::Int) where {T<:AbstractFloat}
    T_obs, n = size(model.Y)
    t_start, t_end = compute_horizon_bounds(T_obs, h, model.lags)
    t_start = max(t_start, 2)
    T_h = t_end - t_start + 1
    k_per_regime = 2 + n * model.lags
    k_total = 2 * k_per_regime
    X_h = Matrix{T}(undef, T_h, k_total)
    F_values = model.state.F_values

    @inbounds for (i, t) in enumerate(t_start:t_end)
        F_t = F_values[t - 1]
        X_h[i, 1] = F_t
        X_h[i, 2] = F_t * model.Y[t, model.shock_var]
        col = 3
        for lag in 1:model.lags, var in 1:n
            X_h[i, col] = F_t * model.Y[t - lag, var]
            col += 1
        end
        X_h[i, k_per_regime + 1] = one(T) - F_t
        X_h[i, k_per_regime + 2] = (one(T) - F_t) * model.Y[t, model.shock_var]
        col = k_per_regime + 3
        for lag in 1:model.lags, var in 1:n
            X_h[i, col] = (one(T) - F_t) * model.Y[t - lag, var]
            col += 1
        end
    end
    return X_h, t_start, t_end
end

"""Check whether cell `(h_idx, j)` is a deterministic own-shock identity (β_E ≡ β_R ≡ 1)."""
@inline function _is_deterministic_state_cell(model::StateLPModel{T}, h_idx::Int, j::Int,
                                               diff_val::T, se_val::T, scale::T) where {T<:AbstractFloat}
    (h_idx == 0 && model.response_vars[j] == model.shock_var) && return true
    tol = sqrt(eps(T)) * max(scale, one(T))
    return se_val <= tol && abs(diff_val) <= tol
end

"""
    test_regime_difference(model::StateLPModel{T}; h::Union{Int,Nothing}=nothing) -> NamedTuple

Test the null hypothesis of equal expansion and recession impulse responses
(``H_0: \\beta_h^E = \\beta_h^R``) in a [`StateLPModel`](@ref) at a specific horizon `h` or
jointly across all horizons `0:model.horizon` via a cross-horizon HAC Wald ``\\chi^2`` test.

The deterministic own-shock identity at `h = 0` (`response == shock_var`, where
`β_E ≡ β_R ≡ 1`) is handled analytically (`t = 0`, `p = 1`) and excluded from the joint Wald
degrees of freedom.

# Arguments
- `model::StateLPModel{T}`: Estimated state-dependent local projection model.

# Keyword Arguments
- `h::Union{Int,Nothing}=nothing`: Specific horizon `0 <= h <= model.horizon` to test; when `nothing`, computes pointwise t-statistics, p-values, and a joint Wald `χ²(df)` test across all non-deterministic horizon-response pairs.

# Returns
- `NamedTuple`: Test statistics (`t_stats`), two-sided p-values (`p_values`), and when `h === nothing`, `joint_test = (wald_stat, df, p_value, avg_t_stat)`.
"""
function test_regime_difference(model::StateLPModel{T}; h::Union{Int,Nothing}=nothing) where {T<:AbstractFloat}
    H = model.horizon
    n_response = length(model.response_vars)
    shock_coef_idx = 2
    k_per_regime = size(model.B_expansion[1], 1)

    if !isnothing(h)
        0 <= h <= H || throw(ArgumentError(
            "test_regime_difference: horizon h=$h is out of bounds for model horizon H=$H — choose h in 0:$H."))
        t_stats = Vector{T}(undef, n_response)
        p_values = Vector{T}(undef, n_response)

        for j in 1:n_response
            b_exp = model.B_expansion[h + 1][shock_coef_idx, j]
            b_rec = model.B_recession[h + 1][shock_coef_idx, j]
            diff_val = b_exp - b_rec
            var_idx = (j - 1) * k_per_regime + shock_coef_idx
            se = sqrt(max(model.vcov_diff[h + 1][var_idx, var_idx], zero(T)))
            if _is_deterministic_state_cell(model, h, j, diff_val, se, max(abs(b_exp), abs(b_rec)))
                t_stats[j] = zero(T)
                p_values[j] = one(T)
            else
                t_stats[j] = diff_val / se
                p_values[j] = T(2 * ccdf(Normal(), Float64(abs(t_stats[j]))))
            end
        end
        return (horizon=h, t_stats=t_stats, p_values=p_values)
    end

    t_stats = Matrix{T}(undef, H + 1, n_response)
    p_values = Matrix{T}(undef, H + 1, n_response)
    active = Tuple{Int,Int}[]
    delta_vec = T[]

    for h_idx in 0:H
        for j in 1:n_response
            b_exp = model.B_expansion[h_idx + 1][shock_coef_idx, j]
            b_rec = model.B_recession[h_idx + 1][shock_coef_idx, j]
            diff_val = b_exp - b_rec
            var_idx = (j - 1) * k_per_regime + shock_coef_idx
            se = sqrt(max(model.vcov_diff[h_idx + 1][var_idx, var_idx], zero(T)))
            if _is_deterministic_state_cell(model, h_idx, j, diff_val, se, max(abs(b_exp), abs(b_rec)))
                t_stats[h_idx + 1, j] = zero(T)
                p_values[h_idx + 1, j] = one(T)
            else
                t_stats[h_idx + 1, j] = diff_val / se
                p_values[h_idx + 1, j] = T(2 * ccdf(Normal(), Float64(abs(t_stats[h_idx + 1, j]))))
                push!(active, (h_idx, j))
                push!(delta_vec, diff_val)
            end
        end
    end

    M = length(active)
    if M == 0
        return (t_stats=t_stats, p_values=p_values,
                joint_test=(wald_stat=zero(T), df=0, p_value=one(T), avg_t_stat=zero(T)))
    end

    # Joint Wald χ²(M) test via stacked cross-horizon / cross-response HAC influence functions
    T_obs = size(model.Y, 1)
    t_start_0 = max(model.lags + 1, 2)
    T_span = T_obs - t_start_0 + 1
    Psi = zeros(T, T_span, M)
    est = model.cov_estimator
    is_white = est isa WhiteEstimator
    is_dk = est isa DriscollKraayEstimator
    fixed_bw = (est isa NeweyWestEstimator || is_dk) ? est.bandwidth : 0

    # Group active cells by horizon so each design matrix X_h is inverted once
    for h_idx in 0:H
        cols_h = findall(pair -> pair[1] == h_idx, active)
        isempty(cols_h) && continue
        X_h, t_start_h, t_end_h = _build_state_lp_design(model, h_idx)
        T_h, k_tot = size(X_h)
        XtX_inv = _equilibrated_gram_inv(X_h' * X_h)
        c_diff = XtX_inv[shock_coef_idx, :] .- XtX_inv[k_per_regime + shock_coef_idx, :]
        cx = X_h * c_diff
        U_h = model.residuals[h_idx + 1]

        # Finite-sample leverage adjustment on OLS residuals (matches HC variant for White,
        # and HC2 leverage 1/√(1 - h_tt) for HAC to eliminate finite-sample Wald size bias)
        lev_scale = if is_white
            variant = est.variant
            if variant === :hc0
                ones(T, T_h)
            elseif variant === :hc1
                fill(sqrt(T(T_h) / T(max(T_h - k_tot, 1))), T_h)
            else
                [begin
                    xi = @view X_h[i, :]
                    denom = max(one(T) - dot(xi, XtX_inv * xi), T(1e-10))
                    variant === :hc2 ? inv(sqrt(denom)) : inv(denom)
                end for i in 1:T_h]
            end
        else
            [begin
                xi = @view X_h[i, :]
                denom = max(one(T) - dot(xi, XtX_inv * xi), T(1e-10))
                inv(sqrt(denom))
            end for i in 1:T_h]
        end

        for m_idx in cols_h
            j = active[m_idx][2]
            u_j = @view U_h[:, j]
            @inbounds for (i, t) in enumerate(t_start_h:t_end_h)
                Psi[t - t_start_0 + 1, m_idx] = lev_scale[i] * cx[i] * u_j[i]
            end
            if is_dk && T_h > 0
                rng_act = (t_start_h - t_start_0 + 1):(t_end_h - t_start_0 + 1)
                mv = mean(@view Psi[rng_act, m_idx])
                @inbounds for idx in rng_act
                    Psi[idx, m_idx] -= mv
                end
            end
        end
    end

    Sigma_delta = if is_white
        S = Matrix{T}(Psi' * Psi)
        (S + S') / 2
    else
        k_sym = (est isa NeweyWestEstimator || is_dk) ? est.kernel : :bartlett
        # Select automatic HAC lag from the stacked score matrix Psi (Andrews 1991, Eq. 6.2)
        L_raw = optimal_bandwidth_andrews(Psi; kernel=k_sym)
        L_use = fixed_bw > 0 ? fixed_bw : min(L_raw, max(1, floor(Int, T_span / max(2 * M, 4))))
        S = _hac_meat(Psi, L_use, k_sym)
        S = (S + S') / 2
        minimum(eigvals(Hermitian(S))) < zero(T) ? _psd_project(S) : S
    end

    wald_stat = max(T(dot(delta_vec, robust_inv(Symmetric(Sigma_delta)) * delta_vec)), zero(T))
    p_joint = T(ccdf(Chisq(M), Float64(wald_stat)))
    avg_t = mean(abs(t_stats[h_idx + 1, j]) for (h_idx, j) in active)

    (t_stats=t_stats, p_values=p_values,
     joint_test=(wald_stat=wald_stat, df=M, p_value=p_joint, avg_t_stat=avg_t))
end

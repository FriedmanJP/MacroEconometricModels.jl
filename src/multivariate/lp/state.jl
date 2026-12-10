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
logistic_transition(z::AbstractVector{T}, gamma::T, c::T) where {T<:AbstractFloat} =
    @. one(T) / (one(T) + exp(-gamma * (z - c)))

logistic_transition(z::T, gamma::T, c::T) where {T<:AbstractFloat} =
    one(T) / (one(T) + exp(-gamma * (z - c)))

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
exponential_transition(z::AbstractVector{T}, gamma::T, c::T) where {T<:AbstractFloat} =
    @. 1 - exp(-gamma * (z - c)^2)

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
indicator_transition(z::AbstractVector{T}, c::T) where {T<:AbstractFloat} = T.(z .>= c)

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
    B = robust_inv(X' * X) * (X' * Ymat)
    resid = Ymat - X * B
    # The shock variable's own horizon-0 equation is fit mechanically — its two regime columns
    # sum to Y[t, shock_var] for any (gamma, c) — so it carries no information about the
    # transition. Exclude it from the objective. For n == 1 there is no other response and the
    # transition is unidentified at h = 0 (guarded in estimate_transition_params).
    ssr = zero(T)
    for var in 1:n
        var == shock_var && continue
        for i in 1:T_h
            ssr += abs2(resid[i, var])
        end
    end
    ssr
end

"""
    estimate_transition_params(Y::AbstractMatrix{T}, shock_var::Int,
                               state_var::AbstractVector{T}; method::Symbol=:nlls,
                               gamma_init::T=T(1.5), lags::Int=4,
                               c_init::Union{T,Symbol}=:median) -> NamedTuple

Estimate smooth transition parameters ``(\\gamma, c)`` by minimizing the horizon-0 state-dependent LP
SSR (`_state_lp_transition_ssr`) over ``(\\gamma, c)`` via `:nlls` (Nelder–Mead in an
unconstrained reparameterization) or `:grid_search`. `lags` should match the lag order of the
downstream [`estimate_state_lp`](@ref) fit so the objective mirrors it.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` multivariate time-series matrix (`n >= 2`).
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `state_var::AbstractVector{T}`: Length-`T_obs` state indicator series.

# Keyword Arguments
- `method::Symbol=:nlls`: Optimization algorithm (`:nlls` for Nelder–Mead or `:grid_search`).
- `gamma_init::T=T(1.5)`: Initial smoothness parameter value for `:nlls`.
- `lags::Int=4`: Number of control lags matching the downstream state-dependent LP specification.
- `c_init::Union{T,Symbol}=:median`: Initial threshold value (`:median`, `:mean`, or numeric scalar).

# Returns
- `NamedTuple`: `(gamma, c, F_values, convergence_info)` containing estimated transition parameters and weights.
"""
function estimate_transition_params(Y::AbstractMatrix{T}, shock_var::Int,
                                    state_var::AbstractVector{T}; method::Symbol=:nlls,
                                    gamma_init::T=T(1.5), lags::Int=4,
                                    c_init::Union{T,Symbol}=:median) where {T<:AbstractFloat}
    length(state_var) == size(Y, 1) || throw(DimensionMismatch(
        "estimate_transition_params: state_var length ($(length(state_var))) must equal Y row count ($(size(Y, 1))) — align state_var with Y."))
    size(Y, 2) == 1 && throw(ArgumentError(
        "estimate_transition_params: cannot identify the state-dependent transition (γ, c) from a " *
        "single series that is also the shock — its horizon-0 own response is fit mechanically for " *
        "any (γ, c). Pass fixed gamma/threshold to estimate_state_lp, or include a response " *
        "variable other than the shock."))

    c0 = c_init isa Symbol ? (c_init == :median ? median(state_var) :
                               c_init == :mean ? mean(state_var) : zero(T)) : c_init

    compute_ssr(gamma, c) = _state_lp_transition_ssr(state_var, Y, shock_var, gamma, c; lags=lags)

    if method == :grid_search
        gamma_grid = T.(range(0.5, 5.0, length=20))
        c_grid = T.(quantile(state_var, range(0.1, 0.9, length=20)))

        best_gamma, best_c, best_ssr = gamma_init, c0, T(Inf)
        for gamma in gamma_grid, c in c_grid
            ssr = compute_ssr(gamma, c)
            if ssr < best_ssr
                best_ssr, best_gamma, best_c = ssr, gamma, c
            end
        end
        (gamma=best_gamma, c=best_c, F_values=logistic_transition(state_var, best_gamma, best_c),
         convergence_info=(method=:grid_search, ssr=best_ssr))
    else  # :nlls — Nelder-Mead optimization over (γ, c)
        # Bounds: γ ∈ [0.1, 100], c ∈ [q05, q95]
        c_lo = T(quantile(state_var, 0.05))
        c_hi = T(quantile(state_var, 0.95))

        # Transform to unconstrained space: γ = exp(γ_raw), c = c_lo + (c_hi - c_lo) * sigmoid(c_raw)
        _sigmoid(x) = one(T) / (one(T) + exp(-x))
        gamma_to_raw(g) = log(g)
        c_to_raw(c) = log((c - c_lo) / (c_hi - c + eps(T)))
        raw_to_gamma(r) = exp(r)
        raw_to_c(r) = c_lo + (c_hi - c_lo) * _sigmoid(r)

        function obj(x)
            g = raw_to_gamma(x[1])
            c = raw_to_c(x[2])
            (g < T(0.01) || g > T(200)) && return T(Inf)
            compute_ssr(g, c)
        end

        x0 = T[gamma_to_raw(gamma_init), c_to_raw(c0)]
        result = _minimize_unconstrained(obj, x0;
            method=:nelder_mead, f_reltol=default_abstol(T), iterations=500)
        converged = result.converged
        iters = result.iterations
        converged || _warn_nonconvergence("estimate_transition_params", iters, 500)
        gamma_opt = raw_to_gamma(result.minimizer[1])
        c_opt = raw_to_c(result.minimizer[2])

        (gamma=gamma_opt, c=c_opt, F_values=logistic_transition(state_var, gamma_opt, c_opt),
         convergence_info=(method=:nlls, iterations=iters,
                          converged=converged))
    end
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

# Returns
- `StateLPModel{T}`: Estimated two-regime local projection model with expansion, recession, and difference covariance matrices.
"""
function estimate_state_lp(Y::AbstractMatrix{T}, shock_var::Int, state_var::AbstractVector{T},
                           horizon::Int; gamma::Union{T,Symbol}=:estimate,
                           threshold::Union{T,Symbol}=:estimate,
                           lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y, 2)),
                           cov_type::Symbol=:newey_west, bandwidth::Int=0,
                           varnames::Vector{String}=["y$i" for i in 1:size(Y, 2)]) where {T<:AbstractFloat}
    T_obs, n = size(Y)
    length(state_var) == T_obs || throw(DimensionMismatch(
        "estimate_state_lp: state_var length ($(length(state_var))) must equal Y row count (T_obs=$T_obs) — align state_var with Y."))

    # Estimate or set transition parameters
    gamma_val, c_val, F_values = if gamma == :estimate || threshold == :estimate
        result = estimate_transition_params(Y, shock_var, state_var; lags=lags,
                                            c_init=threshold isa Symbol ? :median : threshold)
        (gamma == :estimate ? result.gamma : gamma,
         threshold == :estimate ? result.c : (threshold isa Symbol ? result.c : threshold),
         logistic_transition(state_var, gamma == :estimate ? result.gamma : gamma,
                             threshold == :estimate ? result.c : (threshold isa Symbol ? result.c : threshold)))
    else
        c_fixed = threshold isa Symbol ? (threshold == :median ? median(state_var) :
                                           threshold == :mean ? mean(state_var) : zero(T)) : threshold
        (gamma, c_fixed, logistic_transition(state_var, gamma, c_fixed))
    end

    state_transition = StateTransition(state_var, gamma_val, c_val, :logistic)
    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)
    n_response = length(response_vars)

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

        Y_h = build_response_matrix(Y, h, t_start, t_end, response_vars)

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

        XtX_inv = robust_inv(X_h' * X_h)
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

            V_exp[local_idx, local_idx] .= V_h[exp_idx_full, exp_idx_full]
            V_rec[local_idx, local_idx] .= V_h[rec_idx_full, rec_idx_full]
            V_df[local_idx, local_idx] .= V_h[exp_idx_full, exp_idx_full] +
                                           V_h[rec_idx_full, rec_idx_full] -
                                           2 .* V_h[exp_idx_full, rec_idx_full]
        end

        vcov_expansion[h + 1] = V_exp
        vcov_recession[h + 1] = V_rec
        vcov_diff[h + 1] = V_df
    end

    StateLPModel{T}(Matrix{T}(Y), shock_var, response_vars, horizon, lags, state_transition,
                    B_expansion, B_recession, residuals_store, vcov_expansion, vcov_recession,
                    vcov_diff, T_eff, cov_estimator, varnames)
end

estimate_state_lp(Y::AbstractMatrix, shock_var::Int, state_var::AbstractVector,
                  horizon::Int; kwargs...) =
    estimate_state_lp(Float64.(Y), shock_var, Float64.(state_var), horizon; kwargs...)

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
            se_exp[h + 1, j] = sqrt(model.vcov_expansion[h + 1][var_idx, var_idx])
            se_rec[h + 1, j] = sqrt(model.vcov_recession[h + 1][var_idx, var_idx])
            se_diff[h + 1, j] = sqrt(model.vcov_diff[h + 1][var_idx, var_idx])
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

"""
    test_regime_difference(model::StateLPModel{T}; h::Union{Int,Nothing}=nothing) -> NamedTuple

Test the null hypothesis of equal expansion and recession impulse responses in a
[`StateLPModel`](@ref) at a specific horizon `h` or jointly across all horizons `0:model.horizon`.

# Arguments
- `model::StateLPModel{T}`: Estimated state-dependent local projection model.

# Keyword Arguments
- `h::Union{Int,Nothing}=nothing`: Specific horizon `0 <= h <= model.horizon` to test; when `nothing`, computes pointwise t-statistics and p-values across all horizons.

# Returns
- `NamedTuple`: Test statistics (`t_stats`) and two-sided asymptotic p-values (`p_values`) for the regime difference.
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

        for (j, _) in enumerate(model.response_vars)
            diff = model.B_expansion[h + 1][shock_coef_idx, j] - model.B_recession[h + 1][shock_coef_idx, j]
            var_idx = (j - 1) * k_per_regime + shock_coef_idx
            se = sqrt(model.vcov_diff[h + 1][var_idx, var_idx])
            t_stats[j] = diff / se
            p_values[j] = 2 * (1 - cdf(Normal(), abs(t_stats[j])))
        end
        return (horizon=h, t_stats=t_stats, p_values=p_values)
    end

    t_stats = Matrix{T}(undef, H + 1, n_response)
    p_values = Matrix{T}(undef, H + 1, n_response)

    for h_idx in 0:H
        for (j, _) in enumerate(model.response_vars)
            diff = model.B_expansion[h_idx + 1][shock_coef_idx, j] - model.B_recession[h_idx + 1][shock_coef_idx, j]
            var_idx = (j - 1) * k_per_regime + shock_coef_idx
            se = sqrt(model.vcov_diff[h_idx + 1][var_idx, var_idx])
            t_stats[h_idx + 1, j] = diff / se
            p_values[h_idx + 1, j] = 2 * (1 - cdf(Normal(), abs(t_stats[h_idx + 1, j])))
        end
    end

    avg_t = mean(abs.(t_stats))
    (t_stats=t_stats, p_values=p_values, joint_test=(avg_t_stat=avg_t, p_value=2 * (1 - cdf(Normal(), avg_t))))
end

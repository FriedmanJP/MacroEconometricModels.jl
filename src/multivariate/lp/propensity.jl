# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Propensity Score LP (Angrist et al. 2018).
"""


"""
    estimate_propensity_score(treatment::AbstractVector, X::AbstractMatrix{T};
                              method::Symbol=:logit) -> Vector{T}

Estimate binary treatment propensity scores ``P(D_t = 1 \\mid X_t)`` via Newton–Raphson
maximum likelihood under a logit or probit link.

# Arguments
- `treatment::AbstractVector`: Binary treatment indicator vector (`Bool` or integer `0`/`1`).
- `X::AbstractMatrix{T}`: Covariate matrix (`T_obs × k`) predicting treatment assignment.

# Keyword Arguments
- `method::Symbol=:logit`: Binary choice link function (`:logit` or `:probit`).

# Returns
- `Vector{T}`: Estimated propensity scores clamped to `[1e-10, 1 - 1e-10]`.
"""
function estimate_propensity_score(treatment::AbstractVector{Bool}, X::AbstractMatrix{T};
                                   method::Symbol=:logit) where {T<:AbstractFloat}
    _validate_data(X, "X")
    method in (:logit, :probit) || throw(ArgumentError(
        "estimate_propensity_score: unknown method :$method — choose :logit or :probit."))
    n = length(treatment)
    size(X, 1) == n || throw(DimensionMismatch(
        "estimate_propensity_score: X row count ($(size(X, 1))) must equal treatment length ($n)."))
    X_aug = hcat(ones(T, n), X)
    k = size(X_aug, 2)
    y = T.(treatment)
    beta = zeros(T, k)
    dist = Normal(zero(T), one(T))

    function _bern_loglik(b::Vector{T})
        eta_b = X_aug * b
        ll = zero(T)
        @inbounds for i in 1:n
            pi_b = method === :logit ? one(T) / (one(T) + exp(-eta_b[i])) : T(cdf(dist, eta_b[i]))
            pi_b = clamp(pi_b, T(1e-12), one(T) - T(1e-12))
            ll += y[i] * log(pi_b) + (one(T) - y[i]) * log(one(T) - pi_b)
        end
        ll
    end

    ll_curr = _bern_loglik(beta)
    max_iter = 150
    for _ in 1:max_iter
        eta = X_aug * beta
        if method === :logit
            p = @. clamp(one(T) / (one(T) + exp(-eta)), T(1e-10), one(T) - T(1e-10))
            w = @. max(p * (one(T) - p), T(1e-10))
            score = X_aug' * (y .- p)
            hessian = X_aug' * Diagonal(w) * X_aug
        else  # :probit — exact Probit MLE score and Fisher information
            p = @. clamp(T(cdf(dist, eta)), T(1e-10), one(T) - T(1e-10))
            phi = @. max(T(pdf(dist, eta)), T(1e-10))
            denom = @. max(p * (one(T) - p), T(1e-10))
            score_resid = @. (y - p) * phi / denom
            w = @. max(phi^2 / denom, T(1e-10))
            score = X_aug' * score_resid
            hessian = X_aug' * Diagonal(w) * X_aug
        end

        delta = robust_inv(Symmetric((hessian + hessian') / 2)) * score

        # Backtracking line search ensures log-likelihood monotonicity on near-separated data
        step = one(T)
        beta_try = beta .+ delta
        ll_try = _bern_loglik(beta_try)
        for _ in 1:12
            ll_try >= ll_curr - T(1e-12) && break
            step *= T(0.5)
            beta_try = beta .+ step .* delta
            ll_try = _bern_loglik(beta_try)
        end

        max_step = maximum(abs, beta_try .- beta)
        beta = beta_try
        ll_curr = ll_try
        max_step < T(1e-12) && break
    end

    eta = X_aug * beta
    p = method === :logit ? (@. one(T) / (one(T) + exp(-eta))) : (@. T(cdf(dist, eta)))
    clamp.(p, T(1e-10), one(T) - T(1e-10))
end

"""Strictly validate a binary treatment vector (`Bool`, `0`/`1`, rejecting `NaN`/`Inf`/non-binary values)."""
function _validate_lp_binary_treatment(treatment::AbstractVector, fn::AbstractString)
    out = Vector{Bool}(undef, length(treatment))
    @inbounds for (i, v) in enumerate(treatment)
        if v isa Bool
            out[i] = v
        elseif v isa Real
            if v isa AbstractFloat && !isfinite(v)
                throw(ArgumentError(
                    "$fn: treatment must contain finite binary values (0/1 or Bool); got $v at index $i."))
            end
            if v == 0
                out[i] = false
            elseif v == 1
                out[i] = true
            else
                throw(ArgumentError(
                    "$fn: treatment must be binary (0/1 or Bool); got invalid value $v at index $i."))
            end
        else
            throw(ArgumentError(
                "$fn: treatment must be binary (0/1 or Bool); got value $v of type $(typeof(v)) at index $i."))
        end
    end
    return out
end

estimate_propensity_score(treatment::AbstractVector, X::AbstractMatrix{T};
                          method::Symbol=:logit) where {T<:AbstractFloat} =
    estimate_propensity_score(_validate_lp_binary_treatment(treatment, "estimate_propensity_score"), X;
                              method=method)

"""
    inverse_propensity_weights(treatment::AbstractVector{Bool}, propensity::AbstractVector{T};
                               trimming::Tuple{<:Real,<:Real}=(T(0.01), T(0.99)),
                               normalize::Bool=true) -> Vector{T}

Compute inverse propensity score weights (IPW) for treated and control observations with
optional propensity trimming and within-group Hajek normalization.

# Arguments
- `treatment::AbstractVector{Bool}`: Binary treatment indicator vector.
- `propensity::AbstractVector{T}`: Estimated treatment propensity scores.

# Keyword Arguments
- `trimming::Tuple{<:Real,<:Real}=(T(0.01), T(0.99))`: Lower and upper bounds used to clamp extreme propensity scores.
- `normalize::Bool=true`: Rescale weights within treated and control groups so group weights sum to group counts.

# Returns
- `Vector{T}`: Inverse propensity weight vector of length `length(treatment)`.
"""
function inverse_propensity_weights(treatment::AbstractVector{Bool}, propensity::AbstractVector{T};
                                    trimming::Tuple{<:Real,<:Real}=(T(0.01), T(0.99)),
                                    normalize::Bool=true) where {T<:AbstractFloat}
    trim_T = (T(trimming[1]), T(trimming[2]))
    (isfinite(trim_T[1]) && isfinite(trim_T[2]) && zero(T) <= trim_T[1] < trim_T[2] <= one(T)) ||
        throw(ArgumentError(
            "inverse_propensity_weights: trimming=$trimming must satisfy 0 ≤ lower < upper ≤ 1."))
    p_trimmed = clamp.(propensity, trim_T[1], trim_T[2])
    weights = [t ? one(T) / p : one(T) / (one(T) - p) for (t, p) in zip(treatment, p_trimmed)]

    if normalize
        for (idx, mask) in [(findall(treatment), true), (findall(.!treatment), false)]
            isempty(idx) && continue
            w_sum = sum(weights[idx])
            weights[idx] ./= w_sum
            weights[idx] .*= length(idx)
        end
    end
    weights
end

"""
    estimate_propensity_lp(Y::AbstractMatrix{T}, treatment::AbstractVector{Bool},
                           covariates::AbstractMatrix{T}, horizon::Int;
                           ps_method::Symbol=:logit, trimming::Tuple{T,T}=(T(0.01), T(0.99)),
                           lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y, 2)),
                           cov_type::Symbol=:newey_west, bandwidth::Int=0,
                           varnames::Vector{String}=["y1", ..., "yn"]) -> PropensityLPModel{T}

Estimate Local Projections with Inverse Propensity Weighting (Angrist, Jordà & Kuersteiner 2018)
to recover average treatment effect (ATE) impulse responses across horizons `0:horizon`.

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` response data matrix.
- `treatment::AbstractVector{Bool}`: Binary treatment indicator vector of length `T_obs`.
- `covariates::AbstractMatrix{T}`: `T_obs × n_cov` conditioning covariate matrix for the propensity score model.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `ps_method::Symbol=:logit`: Propensity score link (`:logit` or `:probit`).
- `trimming::Tuple{T,T}=(T(0.01), T(0.99))`: Lower and upper clipping bounds on estimated propensity scores.
- `lags::Int=4`: Number of lagged outcome controls included in each weighted LP regression.
- `response_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of response variables.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator (`:newey_west`, `:white`, or `:driscoll_kraay`).
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects horizon-aware automatic bandwidth).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Names for the columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `PropensityLPModel{T}`: Estimated IPW local projection model with ATE responses, robust SEs, and weights.
"""
function estimate_propensity_lp(Y::AbstractMatrix{T}, treatment::AbstractVector{Bool},
                                covariates::AbstractMatrix{T}, horizon::Int;
                                ps_method::Symbol=:logit,
                                trimming::Tuple{<:Real,<:Real}=(T(0.01), T(0.99)),
                                lags::Int=4, response_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                                cov_type::Symbol=:newey_west, bandwidth::Int=0,
                                varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                                dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    _validate_data(covariates, "covariates")
    resp_vec = collect(Int, response_vars)
    vnames_vec = String.(collect(varnames))
    trim_T = (T(trimming[1]), T(trimming[2]))
    T_obs, n = size(Y)
    length(treatment) == T_obs || throw(DimensionMismatch(
        "estimate_propensity_lp: treatment length ($(length(treatment))) must equal Y row count (T_obs=$T_obs) — align treatment with Y."))
    size(covariates, 1) == T_obs || throw(DimensionMismatch(
        "estimate_propensity_lp: covariates row count ($(size(covariates, 1))) must equal Y row count (T_obs=$T_obs) — align covariates with Y."))
    all(1 .<= resp_vec .<= n) || throw(ArgumentError(
        "estimate_propensity_lp: response_vars=$resp_vec contains indices outside 1:$n."))
    horizon >= 0 || throw(ArgumentError(
        "estimate_propensity_lp: horizon must be non-negative, got horizon=$horizon."))
    lags >= 0 || throw(ArgumentError(
        "estimate_propensity_lp: lags must be non-negative, got lags=$lags."))
    n_cov = size(covariates, 2)
    k_req = 2 + n * lags + n_cov
    T_eff_H = T_obs - lags - horizon
    T_eff_H > k_req || throw(SpecificationError(
        "estimate_propensity_lp: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with lags=$lags, k=$k_req) — need T_obs - lags - horizon > $k_req.";
        context="estimate_propensity_lp"))

    propensity = estimate_propensity_score(treatment, covariates; method=ps_method)
    ipw_weights = inverse_propensity_weights(treatment, propensity; trimming=trim_T)
    config = PropensityScoreConfig{T}(ps_method, trim_T, true)
    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)
    n_response = length(resp_vec)

    B = Vector{Matrix{T}}(undef, horizon + 1)
    residuals_store = Vector{Matrix{T}}(undef, horizon + 1)
    vcov_vec = Vector{Matrix{T}}(undef, horizon + 1)
    T_eff = Vector{Int}(undef, horizon + 1)
    ate = Matrix{T}(undef, horizon + 1, n_response)
    ate_se = Matrix{T}(undef, horizon + 1, n_response)

    for h in 0:horizon
        t_start, t_end = compute_horizon_bounds(T_obs, h, lags)
        T_h = t_end - t_start + 1
        T_eff[h + 1] = T_h

        Y_h = build_response_matrix(Y, h, t_start, t_end, resp_vec)
        D_h = treatment[t_start:t_end]
        (any(D_h) && any(.!D_h)) || throw(ArgumentError(
            "estimate_propensity_lp: horizon h=$h trimming leaves zero $(any(D_h) ? "control" : "treated") observations in D_h; reduce horizon/lags or supply data with both treatment arms present."))
        w_h = ipw_weights[t_start:t_end]

        # Build regressor matrix: [1, D, lagged_Y, covariates]
        k = 2 + n * lags + n_cov
        X_h = Matrix{T}(undef, T_h, k)

        @inbounds for (i, t) in enumerate(t_start:t_end)
            X_h[i, 1] = one(T)
            X_h[i, 2] = D_h[i] ? one(T) : zero(T)
            col = 3
            for lag in 1:lags, var in 1:n
                X_h[i, col] = Y[t - lag, var]
                col += 1
            end
            for cov in 1:n_cov
                X_h[i, col] = covariates[t, cov]
                col += 1
            end
        end

        # Weighted least squares
        W = Diagonal(w_h)
        XtWX_inv = robust_inv(X_h' * W * X_h)
        B_h = XtWX_inv * (X_h' * W * Y_h)
        U_h = Y_h - X_h * B_h

        B[h + 1] = B_h
        residuals_store[h + 1] = U_h

        for (j, _) in enumerate(resp_vec)
            ate[h + 1, j] = B_h[2, j]
        end

        # Robust covariance with weights (horizon-aware for NW)
        V_h = zeros(T, k * n_response, k * n_response)
        for eq in 1:n_response
            weighted_u = sqrt.(w_h) .* @view(U_h[:, eq])
            weighted_X = sqrt.(w_h) .* X_h
            V_eq = if cov_estimator isa NeweyWestEstimator && cov_estimator.bandwidth == 0 && h > 0
                auto_bw = optimal_bandwidth_andrews(weighted_u)
                effective_bw = max(auto_bw, h + 1)
                newey_west(weighted_X, weighted_u; bandwidth=effective_bw,
                          kernel=cov_estimator.kernel, prewhiten=cov_estimator.prewhiten)
            else
                robust_vcov(weighted_X, weighted_u, cov_estimator)
            end
            idx = ((eq-1)*k + 1):(eq*k)
            V_h[idx, idx] .= V_eq
        end
        vcov_vec[h + 1] = V_h

        for (j, _) in enumerate(resp_vec)
            ate_se[h + 1, j] = sqrt(max(V_h[(j - 1) * k + 2, (j - 1) * k + 2], zero(T)))
        end
    end

    dts = _coerce_model_dates(dates; len=T_obs)
    PropensityLPModel{T}(Matrix{T}(Y), treatment, resp_vec, Matrix{T}(covariates),
                         horizon, propensity, ipw_weights, B, residuals_store, vcov_vec,
                         ate, ate_se, config, T_eff, cov_estimator, vnames_vec, :ipw, dts)
end

estimate_propensity_lp(Y::AbstractMatrix, treatment::AbstractVector, covariates::AbstractMatrix,
                       horizon::Int; kwargs...) =
    estimate_propensity_lp(Float64.(Y),
                           _validate_lp_binary_treatment(treatment, "estimate_propensity_lp"),
                           Float64.(covariates), horizon; kwargs...)

"""
    estimate_doubly_robust_lp(Y::AbstractMatrix{T}, treatment::AbstractVector{Bool},
                              covariates::AbstractMatrix{T}, horizon::Int;
                              ps_method::Symbol=:logit, trimming::Tuple{T,T}=(T(0.01), T(0.99)),
                              lags::Int=4, response_vars::Vector{Int}=collect(1:size(Y, 2)),
                              cov_type::Symbol=:newey_west, bandwidth::Int=0,
                              varnames::Vector{String}=["y1", ..., "yn"]) -> PropensityLPModel{T}

Estimate doubly robust Local Projection average treatment effects combining inverse propensity
weighting with separate treated and control outcome regressions (AIPW).

# Arguments
- `Y::AbstractMatrix{T}`: `T_obs × n` response data matrix.
- `treatment::AbstractVector{Bool}`: Binary treatment indicator vector of length `T_obs`.
- `covariates::AbstractMatrix{T}`: `T_obs × n_cov` covariate matrix entering both the propensity and outcome models.
- `horizon::Int`: Maximum impulse response horizon.

# Keyword Arguments
- `ps_method::Symbol=:logit`: Propensity score link (`:logit` or `:probit`).
- `trimming::Tuple{T,T}=(T(0.01), T(0.99))`: Lower and upper clipping bounds on estimated propensity scores.
- `lags::Int=4`: Number of lagged outcome controls included in outcome regressions.
- `response_vars::Vector{Int}=collect(1:size(Y, 2))`: Column indices of response variables.
- `cov_type::Symbol=:newey_west`: Robust covariance estimator for influence-function HAC standard errors.
- `bandwidth::Int=0`: HAC lag truncation bandwidth (`0` selects horizon-aware automatic bandwidth).
- `varnames::Vector{String}=["y1", ..., "yn"]`: Names for the columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
- `PropensityLPModel{T}`: Estimated doubly robust local projection model (`estimator == :doubly_robust`).
"""
function estimate_doubly_robust_lp(Y::AbstractMatrix{T}, treatment::AbstractVector{Bool},
                                   covariates::AbstractMatrix{T}, horizon::Int;
                                   ps_method::Symbol=:logit,
                                   trimming::Tuple{<:Real,<:Real}=(T(0.01), T(0.99)),
                                   lags::Int=4, response_vars::AbstractVector{<:Integer}=collect(1:size(Y, 2)),
                                   cov_type::Symbol=:newey_west, bandwidth::Int=0,
                                   varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
                                   dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(Y, "Y")
    _validate_data(covariates, "covariates")
    resp_vec = collect(Int, response_vars)
    vnames_vec = String.(collect(varnames))
    trim_T = (T(trimming[1]), T(trimming[2]))
    T_obs, n = size(Y)
    length(treatment) == T_obs || throw(DimensionMismatch(
        "estimate_doubly_robust_lp: treatment length ($(length(treatment))) must equal Y row count (T_obs=$T_obs) — align treatment with Y."))
    size(covariates, 1) == T_obs || throw(DimensionMismatch(
        "estimate_doubly_robust_lp: covariates row count ($(size(covariates, 1))) must equal Y row count (T_obs=$T_obs) — align covariates with Y."))
    all(1 .<= resp_vec .<= n) || throw(ArgumentError(
        "estimate_doubly_robust_lp: response_vars=$resp_vec contains indices outside 1:$n."))
    horizon >= 0 || throw(ArgumentError(
        "estimate_doubly_robust_lp: horizon must be non-negative, got horizon=$horizon."))
    lags >= 0 || throw(ArgumentError(
        "estimate_doubly_robust_lp: lags must be non-negative, got lags=$lags."))
    n_response = length(resp_vec)
    n_cov = size(covariates, 2)
    k_req = 2 + n * lags + n_cov
    T_eff_H = T_obs - lags - horizon
    T_eff_H > k_req || throw(SpecificationError(
        "estimate_doubly_robust_lp: insufficient effective observations (T_obs=$T_obs, T_eff=$T_eff_H at horizon=$horizon with lags=$lags, k=$k_req) — need T_obs - lags - horizon > $k_req.";
        context="estimate_doubly_robust_lp"))

    propensity = estimate_propensity_score(treatment, covariates; method=ps_method)
    p_trimmed = clamp.(propensity, trim_T[1], trim_T[2])
    ipw_weights = inverse_propensity_weights(treatment, propensity; trimming=trim_T)
    config = PropensityScoreConfig{T}(ps_method, trim_T, true)
    cov_estimator = create_cov_estimator(cov_type, T; bandwidth=bandwidth)

    B = Vector{Matrix{T}}(undef, horizon + 1)
    residuals_store = Vector{Matrix{T}}(undef, horizon + 1)
    vcov_vec = Vector{Matrix{T}}(undef, horizon + 1)
    T_eff = Vector{Int}(undef, horizon + 1)
    ate = Matrix{T}(undef, horizon + 1, n_response)
    ate_se = Matrix{T}(undef, horizon + 1, n_response)

    for h in 0:horizon
        t_start, t_end = compute_horizon_bounds(T_obs, h, lags)
        T_h = t_end - t_start + 1
        T_eff[h + 1] = T_h

        Y_h = build_response_matrix(Y, h, t_start, t_end, resp_vec)
        D_h = treatment[t_start:t_end]
        p_h = p_trimmed[t_start:t_end]

        # Covariates for outcome regression
        k_cov = 1 + n * lags + n_cov
        X_cov = Matrix{T}(undef, T_h, k_cov)
        @inbounds for (i, t) in enumerate(t_start:t_end)
            X_cov[i, 1] = one(T)
            col = 2
            for lag in 1:lags, var in 1:n
                X_cov[i, col] = Y[t - lag, var]
                col += 1
            end
            for cov in 1:n_cov
                X_cov[i, col] = covariates[t, cov]
                col += 1
            end
        end

        treated_idx = findall(D_h)
        control_idx = findall(.!D_h)
        (!isempty(treated_idx) && !isempty(control_idx)) || throw(ArgumentError(
            "estimate_doubly_robust_lp: horizon h=$h trimming leaves zero $(isempty(treated_idx) ? "treated" : "control") observations in D_h; reduce horizon/lags or supply data with both treatment arms present."))

        ate_dr = Vector{T}(undef, n_response)
        ate_se_h = Vector{T}(undef, n_response)

        for (j, _) in enumerate(resp_vec)
            y_j = Y_h[:, j]

            # Outcome regressions
            mu1 = length(treated_idx) > k_cov ?
                  X_cov * (robust_inv(X_cov[treated_idx, :]' * X_cov[treated_idx, :]) *
                           (X_cov[treated_idx, :]' * y_j[treated_idx])) :
                  fill(mean(y_j[treated_idx]), T_h)

            mu0 = length(control_idx) > k_cov ?
                  X_cov * (robust_inv(X_cov[control_idx, :]' * X_cov[control_idx, :]) *
                           (X_cov[control_idx, :]' * y_j[control_idx])) :
                  fill(mean(y_j[control_idx]), T_h)

            # Doubly robust estimator
            psi = [D_h[i] ? (y_j[i] - mu1[i]) / p_h[i] + mu1[i] - mu0[i] :
                            mu1[i] - (y_j[i] - mu0[i]) / (1 - p_h[i]) - mu0[i] for i in 1:T_h]

            ate_dr[j] = mean(psi)
            # The doubly-robust influence functions are MA(h)-correlated across the overlapping
            # horizon-h windows, so an iid std(psi)/sqrt(T_h) understates the SE. Use the
            # Newey-West long-run variance of the demeaned series (bandwidth floor >= h+1),
            # mirroring estimate_propensity_lp; V = LRV/T_h since the design is a single constant.
            psi_c = psi .- mean(psi)
            X1 = ones(T, T_h, 1)
            Vpsi = if cov_estimator isa NeweyWestEstimator && cov_estimator.bandwidth == 0 && h > 0
                effective_bw = max(optimal_bandwidth_andrews(psi_c), h + 1)
                newey_west(X1, psi_c; bandwidth=effective_bw, kernel=cov_estimator.kernel,
                           prewhiten=cov_estimator.prewhiten)
            else
                robust_vcov(X1, psi_c, cov_estimator)
            end
            ate_se_h[j] = sqrt(max(Vpsi[1, 1], zero(T)))
        end

        ate[h + 1, :] = ate_dr
        ate_se[h + 1, :] = ate_se_h

        # Align stored regression coefficients B[h + 1] with the AIPW ATE (row 2 == ate_dr)
        # by fitting the control/intercept block via IPW WLS on y_j - ate_dr[j] * D_h so
        # predict + residuals == Y_h holds exactly, and populate full symmetric PSD vcov
        # calibrated to exact AIPW influence-function variances on row/col 2.
        k = 2 + n * lags + n_cov
        w_h = ipw_weights[t_start:t_end]
        D_vec = T.(D_h)
        X_full = hcat(ones(T, T_h), D_vec, X_cov[:, 2:end])
        W = Diagonal(w_h)
        XcovWXcov_inv = robust_inv(X_cov' * W * X_cov)
        B_h = Matrix{T}(undef, k, n_response)
        for j in 1:n_response
            y_adj = @view(Y_h[:, j]) .- ate_dr[j] .* D_vec
            gamma_j = XcovWXcov_inv * (X_cov' * (w_h .* y_adj))
            B_h[1, j] = gamma_j[1]
            B_h[2, j] = ate_dr[j]
            if k > 2
                B_h[3:k, j] = gamma_j[2:end]
            end
        end
        U_h = Y_h - X_full * B_h
        B[h + 1] = B_h
        residuals_store[h + 1] = U_h

        V_h = zeros(T, k * n_response, k * n_response)
        weighted_X = sqrt.(w_h) .* X_full
        for eq in 1:n_response
            weighted_u = sqrt.(w_h) .* @view(U_h[:, eq])
            V_eq = if cov_estimator isa NeweyWestEstimator && cov_estimator.bandwidth == 0 && h > 0
                auto_bw = optimal_bandwidth_andrews(weighted_u)
                effective_bw = max(auto_bw, h + 1)
                newey_west(weighted_X, weighted_u; bandwidth=effective_bw,
                          kernel=cov_estimator.kernel, prewhiten=cov_estimator.prewhiten)
            else
                robust_vcov(weighted_X, weighted_u, cov_estimator)
            end
            V_eq = (V_eq + V_eq') / 2
            # Congruence scaling D * V_eq * D preserves symmetry and PSD while matching exact AIPW SE on entry (2, 2)
            v22_orig = V_eq[2, 2]
            if v22_orig > eps(T)
                scale_tr = ate_se_h[eq] / sqrt(v22_orig)
                V_eq[2, :] .*= scale_tr
                V_eq[:, 2] .*= scale_tr
            end
            V_eq[2, 2] = ate_se_h[eq]^2
            idx = ((eq - 1) * k + 1):(eq * k)
            V_h[idx, idx] .= (V_eq + V_eq') / 2
        end
        vcov_vec[h + 1] = V_h
    end

    dts = _coerce_model_dates(dates; len=T_obs)
    PropensityLPModel{T}(Matrix{T}(Y), treatment, resp_vec, Matrix{T}(covariates),
                         horizon, propensity, ipw_weights, B, residuals_store, vcov_vec,
                         ate, ate_se, config, T_eff, cov_estimator, vnames_vec, :doubly_robust, dts)
end

estimate_doubly_robust_lp(Y::AbstractMatrix, treatment::AbstractVector, covariates::AbstractMatrix,
                          horizon::Int; kwargs...) =
    estimate_doubly_robust_lp(Float64.(Y),
                              _validate_lp_binary_treatment(treatment, "estimate_doubly_robust_lp"),
                              Float64.(covariates), horizon; kwargs...)

"""
    irf(model::PropensityLPModel{T}; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}
    irf(model::PropensityLPModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) -> LPImpulseResponse{T}

Extract treatment effect (ATE) IRF from PropensityLPModel (default 68% CIs).
"""
function irf(model::PropensityLPModel{T}; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    z = T(_conf_z(lv))
    ci_lower = model.ate .- z .* model.ate_se
    ci_upper = model.ate .+ z .* model.ate_se

    response_names = model.varnames[model.response_vars]
    cov_type_sym = _cov_estimator_symbol(model.cov_estimator)

    LPImpulseResponse{T}(model.ate, ci_lower, ci_upper, model.ate_se, model.horizon,
                         response_names, "Treatment Effect (ATE)", cov_type_sym, T(lv))
end

function irf(model::PropensityLPModel{T}, horizon::Int; conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    _slice_lp_irf(irf(model; conf_level=conf_level), horizon)
end

"""
    propensity_diagnostics(model::PropensityLPModel{T}) -> NamedTuple

Compute propensity score overlap and covariate balance diagnostics before and after inverse
propensity weighting for a fitted [`PropensityLPModel`](@ref).

# Arguments
- `model::PropensityLPModel{T}`: Estimated IPW or doubly robust local projection model.

# Returns
- `NamedTuple`: Diagnostic summary containing treated/control propensity score distributions, common-support overlap statistics, and raw vs. weighted standardized covariate mean differences.
"""
function propensity_diagnostics(model::PropensityLPModel{T}) where {T<:AbstractFloat}
    p = model.propensity_scores
    w = model.ipw_weights
    treated_idx = findall(model.treatment)
    control_idx = findall(.!model.treatment)

    ps_summary = (treated=(min=minimum(p[treated_idx]), max=maximum(p[treated_idx]),
                           mean=mean(p[treated_idx]), std=std(p[treated_idx])),
                  control=(min=minimum(p[control_idx]), max=maximum(p[control_idx]),
                           mean=mean(p[control_idx]), std=std(p[control_idx])))

    overlap_min = max(minimum(p[treated_idx]), minimum(p[control_idx]))
    overlap_max = min(maximum(p[treated_idx]), maximum(p[control_idx]))
    overlap = (common_support=(overlap_min, overlap_max),
               treated_in_support=mean((p[treated_idx] .>= overlap_min) .& (p[treated_idx] .<= overlap_max)),
               control_in_support=mean((p[control_idx] .>= overlap_min) .& (p[control_idx] .<= overlap_max)))

    X = model.covariates
    n_cov = size(X, 2)
    balance_raw = Vector{T}(undef, n_cov)
    balance_weighted = Vector{T}(undef, n_cov)

    for j in 1:n_cov
        x = X[:, j]
        pooled_sd = sqrt((var(x[treated_idx]) + var(x[control_idx])) / 2)
        balance_raw[j] = (mean(x[treated_idx]) - mean(x[control_idx])) / pooled_sd

        w_t, w_c = w[treated_idx], w[control_idx]
        mean_t_w = sum(w_t .* x[treated_idx]) / sum(w_t)
        mean_c_w = sum(w_c .* x[control_idx]) / sum(w_c)
        balance_weighted[j] = (mean_t_w - mean_c_w) / pooled_sd
    end

    (propensity_summary=ps_summary, overlap=overlap,
     balance=(raw_smd=balance_raw, weighted_smd=balance_weighted,
              max_raw=maximum(abs.(balance_raw)), max_weighted=maximum(abs.(balance_weighted))))
end

# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Bridge equation combination nowcasting (Bańbura et al. 2023).

Combines multiple OLS bridge regressions (using pairs of monthly indicators
to predict quarterly GDP) via median combination.
"""

# =============================================================================
# Public API
# =============================================================================

"""
    estimate_nowcast_bridge(Y, nM, nQ; lagM=1, lagQ=1, lagY=1) -> NowcastBridge{T}

Estimate bridge equation combination nowcast.

Each bridge equation uses a pair of monthly indicators (aggregated to quarterly)
plus optional lagged quarterly variables and autoregressive terms to predict
the target quarterly variable (last column).

# Arguments
- `Y::AbstractMatrix` — T_obs × N data matrix (NaN for missing)
- `nM::Int` — number of monthly variables
- `nQ::Int` — number of quarterly variables (last `nQ` columns)

# Keyword Arguments
- `lagM::Int=1` — lags for monthly indicators (after quarterly aggregation)
- `lagQ::Int=1` — lags for quarterly indicators
- `lagY::Int=1` — autoregressive lags for target variable
- `dates::Union{Nothing,Vector{String}}=nothing` — optional observation date labels attached to the returned result
- `varnames`: optional variable display names overriding default column labels.

# Returns
`NowcastBridge{T}` with combined and individual nowcasts.

# References
- Bańbura, M., Belousova, I., Bodnár, K. & Tóth, M. B. (2023).
  Nowcasting Employment in the Euro Area. ECB Working Paper No 2815.
"""
function estimate_nowcast_bridge(Y::AbstractMatrix, nM::Int, nQ::Int;
                        lagM::Int=1, lagQ::Int=1, lagY::Int=1,
                        dates::Union{Nothing,AbstractVector}=nothing,
                        varnames::Union{Nothing,Vector{String}}=nothing)
    T_obs, N = size(Y)
    nM >= 1 || throw(ArgumentError("nM must be >= 1, got $nM"))
    nQ >= 1 || throw(ArgumentError("nQ must be >= 1, got $nQ"))
    N == nM + nQ || throw(ArgumentError("nM ($nM) + nQ ($nQ) must equal N ($N)"))
    T_obs >= 3 || throw(ArgumentError("Not enough observations (T=$T_obs); need T >= 3"))
    any(isinf, Y) && throw(ArgumentError("Y contains Inf/-Inf values; use NaN for missing observations"))
    lagM >= 0 || throw(ArgumentError("lagM must be >= 0"))
    lagQ >= 0 || throw(ArgumentError("lagQ must be >= 0"))
    lagY >= 0 || throw(ArgumentError("lagY must be >= 0"))

    Tf = eltype(Y) <: AbstractFloat ? eltype(Y) : Float64
    Ymat = Matrix{Tf}(Y)

    # Fill missing monthly values via forward-fill + interpolation
    X_sm = _bridge_fill_monthly(Ymat, nM)

    # Aggregate monthly to quarterly (3-month averages). Use ceil-division so the current,
    # partially-observed quarter — the very quarter a nowcast exists to produce — gets a row;
    # _bridge_m2q already averages only the observed months of a short final quarter.
    n_quarters = cld(T_obs, 3)
    Xm_q = _bridge_m2q(X_sm[:, 1:nM], n_quarters)  # n_quarters × nM

    # Quarterly variables: extract observed value within each quarter (typically the
    # quarter-end month 3q), preserving NaN whenever a quarter has not yet been released.
    Xq = fill(Tf(NaN), n_quarters, nQ)
    for q in 1:n_quarters
        t_s = (q - 1) * 3 + 1
        t_e = min(q * 3, T_obs)
        for j in 1:nQ
            col_idx = nM + j
            for t in t_e:-1:t_s
                if !isnan(X_sm[t, col_idx])
                    Xq[q, j] = X_sm[t, col_idx]
                    break
                end
            end
        end
    end

    # Target variable: last quarterly variable
    Y_target = Xq[:, nQ]

    # Generate bridge equation combinations
    # Each equation: pair of monthly + optional quarterly regressors
    equations = _bridge_combinations(nM, nQ - 1)  # exclude target from quarterly
    n_equations = size(equations, 1)

    # Estimate each bridge equation
    max_lag = max(lagM, lagQ, lagY)
    t_start = max_lag + 1
    t_end_est = n_quarters

    # Find last non-NaN quarter for target
    while t_end_est >= t_start && isnan(Y_target[t_end_est])
        t_end_est -= 1
    end

    coefficients = Vector{Vector{Tf}}(undef, n_equations)
    Y_individual = fill(Tf(NaN), n_quarters, n_equations)

    for eq in 1:n_equations
        m1, m2 = equations[eq, 1], equations[eq, 2]

        # Build regressor matrix for this equation
        X_eq, y_eq, valid_range = _bridge_build_equation(
            Xm_q, Xq, Y_target, m1, m2, nQ, lagM, lagQ, lagY,
            t_start, t_end_est)

        if length(valid_range) < 3 || size(X_eq, 1) < size(X_eq, 2) + 1
            coefficients[eq] = zeros(Tf, 0)
            continue
        end

        # OLS with robust inversion to handle near-singular designs
        XtX = X_eq' * X_eq
        b = try
            XtX_reg = XtX + Tf(1e-6) * I(size(X_eq, 2))
            XtX_reg \ (X_eq' * y_eq)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            # Fall back to robust_inv for numerically difficult cases
            robust_inv(XtX + Tf(1e-4) * I(size(X_eq, 2))) * (X_eq' * y_eq)
        end
        coefficients[eq] = b

        # In-sample and out-of-sample predictions (allow NaN target for unreleased quarters,
        # falling back iteratively to prior predictions when multi-quarter trailing targets are NaN)
        y_pred_hist = copy(Y_target)
        for q in t_start:n_quarters
            X_q_pred, _, _ = _bridge_build_equation(
                Xm_q, Xq, Y_target, m1, m2, nQ, lagM, lagQ, lagY,
                q, q; require_target=false, Y_target_pred=y_pred_hist)
            if !isempty(X_q_pred) && size(X_q_pred, 2) == length(b) && all(isfinite, X_q_pred)
                pred_q = dot(X_q_pred[1, :], b)
                Y_individual[q, eq] = pred_q
                if isnan(y_pred_hist[q])
                    y_pred_hist[q] = pred_q
                end
            end
        end
    end

    # Combine via median across equations (robust to outliers)
    Y_nowcast = zeros(Tf, n_quarters)
    for q in 1:n_quarters
        preds = filter(!isnan, Y_individual[q, :])
        Y_nowcast[q] = isempty(preds) ? Tf(NaN) : median(preds)
    end

    dts = _coerce_model_dates(dates; len=T_obs)
    vns = varnames === nothing ? nothing : (length(varnames) == N ? Vector{String}(varnames) :
          throw(ArgumentError("varnames length ($(length(varnames))) must match N ($N)")))
    NowcastBridge{Tf}(X_sm, Y_nowcast, Y_individual, n_equations,
                      coefficients, nM, nQ, lagM, lagQ, lagY, Ymat, dts, vns)
end

# =============================================================================
# Helpers
# =============================================================================

"""Fill missing monthly values (columns `1:nM` only) via linear interpolation and forward/backward fill."""
function _bridge_fill_monthly(Y::Matrix{T}, nM::Int) where {T<:AbstractFloat}
    X = copy(Y)
    N = size(Y, 2)
    T_obs = size(Y, 1)

    for j in 1:min(nM, N)
        # Linear interpolation for interior gaps; never touch quarterly columns (nM+1):N
        for i in 1:T_obs
            if isnan(X[i, j])
                lo = i - 1
                while lo >= 1 && isnan(X[lo, j])
                    lo -= 1
                end
                hi = i + 1
                while hi <= T_obs && isnan(X[hi, j])
                    hi += 1
                end
                if lo >= 1 && hi <= T_obs
                    X[i, j] = X[lo, j] + (X[hi, j] - X[lo, j]) * T(i - lo) / T(hi - lo)
                elseif lo >= 1
                    X[i, j] = X[lo, j]  # forward fill
                elseif hi <= T_obs
                    X[i, j] = X[hi, j]  # backward fill
                else
                    valid = filter(!isnan, Y[:, j])
                    X[i, j] = isempty(valid) ? zero(T) : mean(valid)
                end
            end
        end
    end
    return X
end

"""Aggregate monthly data to quarterly (3-month average)."""
function _bridge_m2q(Xm::Matrix{T}, n_quarters::Int) where {T<:AbstractFloat}
    nM = size(Xm, 2)
    Xq = zeros(T, n_quarters, nM)
    for q in 1:n_quarters
        t_start = (q - 1) * 3 + 1
        t_end = min(q * 3, size(Xm, 1))
        n_months = t_end - t_start + 1
        Xq[q, :] = vec(mean(Xm[t_start:t_end, :], dims=1))
    end
    return Xq
end

"""Generate bridge equation combinations: all `binomial(nM, 2)` pairs plus `nM` univariate equations (`nM*(nM+1)÷2` total)."""
function _bridge_combinations(nM::Int, nQ_other::Int)
    combos = Matrix{Int}(undef, 0, 2)
    # All pairs of monthly indicators
    for i in 1:nM
        for j in (i + 1):nM
            combos = vcat(combos, [i j])
        end
    end
    # Also univariate equations
    for i in 1:nM
        combos = vcat(combos, [i i])
    end
    return combos
end

"""Build regressor matrix for a single bridge equation."""
function _bridge_build_equation(Xm_q::Matrix{T}, Xq::Matrix{T}, Y_target::Vector{T},
                                 m1::Int, m2::Int, nQ::Int,
                                 lagM::Int, lagQ::Int, lagY::Int,
                                 t_start::Int, t_end::Int;
                                 require_target::Bool=true,
                                 Y_target_pred::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
    n_quarters = length(Y_target)
    t_start > t_end && return Matrix{T}(undef, 0, 0), T[], Int[]
    valid = collect(t_start:min(t_end, n_quarters))

    # Filter out quarters with NaN target during OLS estimation only; out-of-sample
    # nowcast quarters have NaN target by construction.
    if require_target
        valid = filter(t -> !isnan(Y_target[t]), valid)
    end
    isempty(valid) && return Matrix{T}(undef, 0, 0), T[], Int[]

    y_src = Y_target_pred === nothing ? Y_target : Y_target_pred
    n_obs = length(valid)
    regressors = ones(T, n_obs, 1)  # intercept

    # Monthly indicator lags. `unique` collapses univariate equations (m1 == m2), which
    # would otherwise enter the same indicator twice and make the design rank-deficient.
    nM_cols = size(Xm_q, 2)
    for lag in 0:lagM
        for m in unique((m1, m2))
            if m <= nM_cols
                col = fill(T(NaN), n_obs)
                for (i, t) in enumerate(valid)
                    t_lag = t - lag
                    if 1 <= t_lag <= size(Xm_q, 1)
                        col[i] = Xm_q[t_lag, m]
                    end
                end
                regressors = hcat(regressors, col)
            end
        end
    end

    # Quarterly indicator lags (excluding target)
    nQ_other = nQ - 1
    for lag in 1:lagQ
        for q in 1:nQ_other
            col = fill(T(NaN), n_obs)
            for (i, t) in enumerate(valid)
                t_lag = t - lag
                if 1 <= t_lag <= size(Xq, 1)
                    v = Xq[t_lag, q]
                    if isnan(v) && !require_target
                        # Out-of-sample fallback to most recent observed quarter for regressor q
                        s = findlast(idx -> !isnan(Xq[idx, q]), 1:t_lag)
                        v = s === nothing ? zero(T) : Xq[s, q]
                    end
                    col[i] = v
                end
            end
            regressors = hcat(regressors, col)
        end
    end

    # Autoregressive lags
    for lag in 1:lagY
        col = fill(T(NaN), n_obs)
        for (i, t) in enumerate(valid)
            t_lag = t - lag
            if 1 <= t_lag <= n_quarters
                v = y_src[t_lag]
                if isnan(v) && !require_target
                    s = findlast(idx -> !isnan(y_src[idx]), 1:t_lag)
                    v = s === nothing ? zero(T) : y_src[s]
                end
                col[i] = v
            end
        end
        regressors = hcat(regressors, col)
    end

    # During estimation, drop rows with any missing lagged regressor rather than substituting 0
    if require_target
        keep = [all(isfinite, @view(regressors[i, :])) for i in 1:n_obs]
        if !all(keep)
            regressors = regressors[keep, :]
            valid = valid[keep]
            isempty(valid) && return Matrix{T}(undef, 0, 0), T[], Int[]
        end
    end

    y = T[Y_target[t] for t in valid]
    return regressors, y, valid
end

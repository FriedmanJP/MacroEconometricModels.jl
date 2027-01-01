# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
VECM estimation via Johansen MLE and Engle-Granger two-step, with VAR conversion.
"""


# =============================================================================
# Core Estimation
# =============================================================================

"""
    estimate_vecm(Y, p; rank=:auto, deterministic=:constant, method=:johansen,
                  significance=0.05, varnames=..., dates=nothing) -> VECMModel

Estimate a Vector Error Correction Model via Johansen MLE or Engle–Granger two-step regression.

# Arguments
- `Y::AbstractMatrix{T}`: Data matrix (`T_obs × n`) in levels.
- `p::Int`: Underlying VAR order (VECM has `p - 1` lagged differences).

# Keyword Arguments
- `rank::Union{Symbol,Int}=:auto`: Cointegrating rank; `:auto` selects via Johansen trace test, or pass an integer in `0:n`.
- `deterministic::Union{Symbol,Int}=:constant`: Deterministic trend specification (`:none`, `:constant`, `:trend`, or Johansen case `1:5`).
- `method::Symbol=:johansen`: Estimation method (`:johansen` or `:engle_granger` for bivariate `rank=1`).
- `significance::Real=0.05`: Significance level for automatic rank selection.
- `varnames::AbstractVector{<:AbstractString}=["y1", ..., "yn"]`: Names for the `n` endogenous series.
- `dates::Union{Nothing,Vector{String}}=nothing`: Optional length-`T_obs` observation date labels attached to the model.

# Returns
- `VECMModel{T}`: Estimated VECM containing `alpha`, `beta`, `Gamma`, residuals, and diagnostics.

# Examples
```julia
Y = cumsum(randn(200, 3), dims=1)
Y[:, 2] = Y[:, 1] + 0.1 * randn(200)
m = estimate_vecm(Y, 2)
```
"""
function estimate_vecm(
    Y::AbstractMatrix{T},
    p::Int;
    rank::Union{Symbol,Int}=:auto,
    deterministic::Union{Symbol,Int}=:constant,
    method::Symbol=:johansen,
    significance::Real=0.05,
    varnames::AbstractVector{<:AbstractString}=["y$i" for i in 1:size(Y, 2)],
    dates::Union{Nothing,Vector{String}}=nothing,
) where {T<:AbstractFloat}
    vnames = String.(varnames)
    case, det_sym = _parse_deterministic(deterministic)
    method ∈ (:johansen, :engle_granger) ||
        throw(ArgumentError("method must be :johansen or :engle_granger"))

    T_obs, n = size(Y)
    p < 1 && throw(ArgumentError("Number of lags p must be at least 1"))
    _vecm_check_sample_size(T_obs, n, p, case, "estimate_vecm")
    dates !== nothing && length(dates) != T_obs && throw(ArgumentError(
        "dates length ($(length(dates))) must equal number of observations ($T_obs)"))
    dts = dates === nothing ? nothing : copy(dates)
    if rank !== :auto
        r_chk = rank::Int
        r_chk < 0 && throw(ArgumentError("rank must be non-negative"))
        r_chk > n && throw(ArgumentError("rank cannot exceed number of variables ($n)"))
    end

    _validate_data(Y, "Y")
    _vecm_validate_noncollinear(Y, vnames, "estimate_vecm")

    if method == :engle_granger
        return _estimate_vecm_engle_granger(Y, p, det_sym, rank, vnames, dts)
    end

    # === Johansen MLE ===

    # Run Johansen test for rank selection
    joh = _vecm_johansen_guarded(Y, p, det_sym, significance, "estimate_vecm")

    # Determine rank
    r = if rank === :auto
        _select_rank_trace(joh, significance)
    else
        rank::Int
    end

    r < 0 && throw(ArgumentError("rank must be non-negative"))
    r > n && throw(ArgumentError("rank cannot exceed number of variables ($n)"))

    # Handle edge case: r == 0
    if r == 0
        return _vecm_rank_zero(Matrix{T}(Y), p, n, det_sym, joh, vnames, dts)
    end

    mom = _johansen_moments(Y, p, det_sym)
    T_eff = mom.T_eff
    Y_lag_aug = mom.Y_lag_aug
    dY_lags = mom.dY_lags
    dY_eff = mom.dY_eff
    S00 = mom.S00
    S11 = mom.S11
    S01 = mom.S01
    S10 = S01'

    # Solve generalized eigenvalue problem: |λ S11 - S10 S00⁻¹ S01| = 0
    S00_inv = robust_inv(S00)
    A = _singular_guard(
        () -> S11 \ (S10 * S00_inv * S01),
        S11,
        "estimate_vecm",
        "moment matrix S11 is singular in generalized eigenvalue problem",
    )
    eig = eigen(A)
    idx = sortperm(real.(eig.values), rev=true)
    eigvecs = real.(eig.vectors[:, idx])

    # Extract top r eigenvectors and Phillips-normalize (pivoting automatically if rows 1:r are singular)
    beta_star_raw = eigvecs[:, 1:r]
    beta_star = _phillips_normalize(beta_star_raw, r; n_endog=n)

    # Endogenous cointegrating matrix: n × r
    beta = Matrix{T}(beta_star[1:n, :])

    # Adjustment matrix alpha: n × r
    alpha = Matrix{T}(S01 * beta_star * robust_inv(Matrix{T}(beta_star' * S11 * beta_star)))

    # Cointegrating error-correction term: T_eff × r
    ecm = Y_lag_aug * beta_star

    # Target for short-run regression
    target = dY_eff - ecm * alpha'

    local Gamma::Vector{Matrix{T}}
    local mu::Vector{T}
    local trend_vec::Vector{T}
    local U::Matrix{T}

    if case == 1
        mu = zeros(T, n)
        trend_vec = zeros(T, n)
        if size(dY_lags, 2) > 0
            B_sr = robust_inv(dY_lags' * dY_lags) * (dY_lags' * target)
            U = target - dY_lags * B_sr
            Gamma = Matrix{T}[]
            col = 1
            for _ in 1:(p-1)
                push!(Gamma, Matrix{T}(B_sr[col:col+n-1, :]'))
                col += n
            end
        else
            U = target
            Gamma = Matrix{T}[]
        end
    elseif case == 2
        # Case 2: restricted constant rho in cointegrating relation
        rho = vec(beta_star[n+1, :])  # r-element vector
        mu = vec(alpha * rho)         # n-element vector (mu = alpha * rho)
        trend_vec = zeros(T, n)
        if size(dY_lags, 2) > 0
            B_sr = robust_inv(dY_lags' * dY_lags) * (dY_lags' * target)
            U = target - dY_lags * B_sr
            Gamma = Matrix{T}[]
            col = 1
            for _ in 1:(p-1)
                push!(Gamma, Matrix{T}(B_sr[col:col+n-1, :]'))
                col += n
            end
        else
            U = target
            Gamma = Matrix{T}[]
        end
    elseif case == 3 || case == 4
        # Case 3: unrestricted constant in differences
        # Case 4: restricted trend tau_c in ECM (trend_vec = alpha * tau_c), unrestricted constant in differences
        const_col = ones(T, T_eff)
        X_reg = isempty(dY_lags) ? reshape(const_col, :, 1) : hcat(const_col, dY_lags)
        B_sr = robust_inv(X_reg' * X_reg) * (X_reg' * target)
        U = target - X_reg * B_sr
        mu = vec(B_sr[1, :])
        trend_vec = case == 4 ? vec(alpha * vec(beta_star[n+1, :])) : zeros(T, n)
        Gamma = Matrix{T}[]
        col = 2
        for _ in 1:(p-1)
            push!(Gamma, Matrix{T}(B_sr[col:col+n-1, :]'))
            col += n
        end
    else  # case == 5
        # Case 5: unrestricted trend and constant in differences
        const_col = ones(T, T_eff)
        trend_col = T.(1:T_eff)
        X_reg = if isempty(dY_lags)
            hcat(const_col, trend_col)
        else
            hcat(const_col, trend_col, dY_lags)
        end
        B_sr = robust_inv(X_reg' * X_reg) * (X_reg' * target)
        U = target - X_reg * B_sr
        mu = vec(B_sr[1, :])
        trend_vec = vec(B_sr[2, :])
        Gamma = Matrix{T}[]
        col = 3
        for _ in 1:(p-1)
            push!(Gamma, Matrix{T}(B_sr[col:col+n-1, :]'))
            col += n
        end
    end

    Pi = alpha * beta'
    Sigma = (U' * U) / T_eff

    k_total = _vecm_n_params(n, p, r, case)

    log_det = logdet_safe(Sigma)
    loglik = -T(T_eff * n / 2) * log(T(2π)) - T(T_eff / 2) * log_det - T(T_eff * n / 2)
    aic_val = log_det + 2 * k_total / T_eff
    bic_val = log_det + k_total * log(T_eff) / T_eff
    hqic_val = log_det + 2 * k_total * log(log(T_eff)) / T_eff

    return VECMModel{T}(
        Matrix{T}(Y), p, r, alpha, beta, Pi, Gamma, mu, U, Sigma,
        aic_val, bic_val, hqic_val, loglik,
        det_sym, :johansen, joh, vnames, dts, trend_vec,
    )
end

@float_fallback estimate_vecm Y

# =============================================================================
# Rank Selection
# =============================================================================

"""
    select_vecm_rank(Y, p; criterion=:trace, significance=0.05, deterministic=:constant) -> Int

Select the cointegrating rank ``r \\in \\{0, \\dots, n\\}`` of an `n`-variable system in levels
using sequential Johansen trace or maximum-eigenvalue cointegration tests.

# Arguments
- `Y::AbstractMatrix{T}`: Data matrix (`T_obs × n`) in levels.
- `p::Int`: Underlying VAR lag order (`>= 1`).

# Keyword Arguments
- `criterion::Symbol=:trace`: Sequential Johansen test statistic (`:trace` or `:max_eigen`).
- `significance::Real=0.05`: Nominal test significance level.
- `deterministic::Union{Symbol,Int}=:constant`: Deterministic specification (`:none`, `:constant`, `:trend`, or Johansen case `1:5`).

# Returns
- `Int`: Selected cointegrating rank `r`.
"""
function select_vecm_rank(
    Y::AbstractMatrix{T},
    p::Int;
    criterion::Symbol=:trace,
    significance::Real=0.05,
    deterministic::Union{Symbol,Int}=:constant,
) where {T<:AbstractFloat}
    criterion ∈ (:trace, :max_eigen) ||
        throw(ArgumentError("criterion must be :trace or :max_eigen"))

    case, det_sym = _parse_deterministic(deterministic)
    T_obs, n = size(Y)
    p < 1 && throw(ArgumentError("Number of lags p must be at least 1"))
    _vecm_check_sample_size(T_obs, n, p, case, "select_vecm_rank")
    _validate_data(Y, "Y")
    _vecm_validate_noncollinear(Y, ["y$i" for i in 1:n], "select_vecm_rank")
    joh = _vecm_johansen_guarded(Y, p, det_sym, significance, "select_vecm_rank")

    if criterion == :trace
        return _select_rank_trace(joh, significance)
    else
        return _select_rank_max_eigen(joh, significance)
    end
end

select_vecm_rank(Y::AbstractMatrix, p::Int; kwargs...) = select_vecm_rank(Float64.(Y), p; kwargs...)

# =============================================================================
# VAR Conversion
# =============================================================================

"""
    to_var(vecm::VECMModel; warn_trend::Bool=true) -> VARModel

Convert VECM to VAR in levels representation.

The VECM: ΔYₜ = ΠYₜ₋₁ + Σᵢ ΓᵢΔYₜ₋ᵢ + μ + uₜ
maps to VAR: Yₜ = c + A₁Yₜ₋₁ + ... + AₚYₜ₋ₚ + uₜ

with:
- A₁ = Π + Iₙ + Γ₁
- Aᵢ = Γᵢ - Γᵢ₋₁  for i = 2, ..., p-1
- Aₚ = -Γₚ₋₁

Note: `VARModel` represents trend-free systems (intercept + lags only). Under Johansen
Cases 4 and 5 (`deterministic=:trend` or `:unrestricted_trend`), `A₁..Aₚ`, residuals `U`,
and `Sigma` (and hence IRF/FEVD) remain exact, while the linear trend vector `vecm.trend`
cannot be stored in `VARModel.B`; use `forecast(vecm, h)` directly for trend-preserving
forecasts.

# Keyword Arguments
- `warn_trend::Bool=true`: emit a warning when converting a trend-bearing VECM (Cases 4–5) whose linear trend term cannot be represented in `VARModel.B`.
"""
function to_var(vecm::VECMModel{T}; warn_trend::Bool=true) where {T}
    n = nvars(vecm)
    p = vecm.p
    has_nonzero_trend = any(!iszero, vecm.trend)
    if warn_trend && has_nonzero_trend
        @warn "to_var(::VECMModel): VECM contains a non-zero linear time trend (Johansen Case 4/5). " *
              "VARModel does not store deterministic linear trends; AR matrices A₁..Aₚ, U, and Sigma " *
              "(and IRF/FEVD) are exact, but predict/forecast on the returned VARModel omit the linear " *
              "trend — use forecast(vecm, h) directly."
    end

    # Build A coefficient matrices
    A = Vector{Matrix{T}}(undef, p)
    In = Matrix{T}(I, n, n)

    if p == 1
        # Only Pi, no Gamma
        A[1] = vecm.Pi + In
    else
        A[1] = vecm.Pi + In + vecm.Gamma[1]
        for i in 2:(p-1)
            A[i] = vecm.Gamma[i] - vecm.Gamma[i-1]
        end
        A[p] = -vecm.Gamma[p-1]
    end

    # Stack into B matrix: [intercept; vec(A₁'); ...; vec(Aₚ')]
    k = 1 + n * p
    B = Matrix{T}(undef, k, n)
    B[1, :] = vecm.mu

    for i in 1:p
        rows = (2 + (i-1)*n):(1 + i*n)
        B[rows, :] = A[i]'
    end

    # Compute residuals from VAR representation (preserving any Case 4/5 linear trend)
    Y_eff, X = construct_var_matrices(vecm.Y, p)
    T_eff = size(Y_eff, 1)
    U = Y_eff - X * B
    if any(!iszero, vecm.trend)
        U .-= T.(1:T_eff) * vecm.trend'
    end

    # Covariance and information criteria (system parameter count n·k; #522)
    Sigma = (U'U) / T_eff
    log_det = logdet_safe(Sigma)
    k_sys = n * k
    aic_val = log_det + 2 * k_sys / T_eff
    bic_val = log_det + k_sys * log(T_eff) / T_eff
    hqic_val = log_det + 2 * k_sys * log(log(T_eff)) / T_eff

    VARModel(vecm.Y, p, B, U, Sigma, aic_val, bic_val, hqic_val, vecm.varnames, vecm.dates)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

StatsAPI.coef(m::VECMModel) = vcat(vec(m.alpha), [vec(G) for G in m.Gamma]..., m.mu)
StatsAPI.residuals(m::VECMModel) = m.U
StatsAPI.nobs(m::VECMModel) = size(m.Y, 1)
StatsAPI.aic(m::VECMModel) = m.aic
StatsAPI.bic(m::VECMModel) = m.bic
StatsAPI.loglikelihood(m::VECMModel) = m.loglik
StatsAPI.islinear(::VECMModel) = true

function _vecm_n_params(n::Int, p::Int, r::Int, case::Int)
    k_pi = 2 * n * r - r * r
    k_gamma = n * n * (p - 1)
    k_det = if case == 1
        0
    elseif case == 2
        r
    elseif case == 3
        n
    elseif case == 4
        n + r
    else  # case == 5
        2 * n
    end
    return k_pi + k_gamma + k_det
end

function _vecm_check_sample_size(T_obs::Int, n::Int, p::Int, case::Int, caller::AbstractString)
    T_obs < n + p + 10 && throw(ArgumentError(
        "Not enough observations for $caller (T=$T_obs, n=$n, p=$p; need T >= $(n + p + 10))"))
    k_Z = n * (p - 1) + (case ∈ (3, 4) ? 1 : case == 5 ? 2 : 0)
    T_eff = T_obs - p
    T_eff <= k_Z + n && throw(ArgumentError(
        "Underdetermined VECM in $caller: effective observations T_eff = $T_eff must exceed " *
        "short-run/deterministic regressors plus n (size(Z, 2) + n = $(k_Z + n); need T > $(p + k_Z + n))."))
    return nothing
end

function StatsAPI.dof(m::VECMModel)
    case, _ = _parse_deterministic(m.deterministic)
    return _vecm_n_params(nvars(m), m.p, m.rank, case)
end

function StatsAPI.predict(m::VECMModel{T}) where {T}
    # In-sample fitted values (in differences)
    dY = diff(m.Y; dims=1)
    dY_fitted = dY[m.p:end, :] - m.U
    return dY_fitted
end

# =============================================================================
# Internal Helpers
# =============================================================================

"""Validate that `Y` and `diff(Y; dims=1)` have no exact or near-exact column linear identities."""
function _vecm_validate_noncollinear(
    Y::AbstractMatrix{T},
    vnames::AbstractVector{<:AbstractString},
    caller::AbstractString,
) where {T<:AbstractFloat}
    rtol = max(T(1e-10), T(100) * eps(T))
    _, omitted_y, cond_y = _detect_collinear_columns(Y, vnames; rtol=rtol)
    if !isempty(omitted_y)
        throw(SingularSystemError(
            "$caller: Y has exact or near-exact column linear dependence " *
            "(collinear columns: $(join(omitted_y, ", "))).";
            cond=cond_y, collinear_vars=omitted_y,
        ))
    end
    if size(Y, 1) >= 2
        dY = diff(Y; dims=1)
        _, omitted_dy, cond_dy = _detect_collinear_columns(dY, vnames; rtol=rtol)
        if !isempty(omitted_dy)
            throw(SingularSystemError(
                "$caller: first-differenced Y has exact or near-exact column linear dependence " *
                "(collinear columns: $(join(omitted_dy, ", "))).";
                cond=cond_dy, collinear_vars=omitted_dy,
            ))
        end
    end
    return nothing
end

"""Call `johansen_test` with a narrowed singularity guard converting LAPACK failures into `SingularSystemError`."""
function _vecm_johansen_guarded(
    Y::AbstractMatrix{T},
    p::Int,
    det_sym::Symbol,
    significance::Real,
    caller::AbstractString,
) where {T<:AbstractFloat}
    try
        return test_johansen(Y, p; trend=det_sym, alpha=significance)
    catch e
        if e isa LinearAlgebra.SingularException ||
           e isa LinearAlgebra.PosDefException ||
           e isa LinearAlgebra.LAPACKException
            mom_err = _johansen_moments(Y, p, det_sym)
            c = try Float64(cond(mom_err.S11)) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); Inf end
            throw(SingularSystemError("$caller: Johansen moment matrix S11 is singular"; cond=c))
        end
        rethrow(e)
    end
end

# Convenience overload: recompute the moments from an estimated VECMModel.
_johansen_moments(m::VECMModel) = _johansen_moments(m.Y, m.p, m.deterministic)

# _select_rank_trace relocated to src/teststat/johansen.jl as the single source of the
# trace-rank rule (shared with johansen_test via _rank_from_trace). (B1/T171)

function _select_rank_max_eigen(joh::JohansenResult{T}, significance::Real) where {T}
    n = length(joh.max_eigen_stats)
    cv_col = significance <= 0.01 ? 3 : significance <= 0.05 ? 2 : 1
    r = 0
    for i in 0:(n-1)
        if joh.max_eigen_stats[i+1] > joh.critical_values_max[i+1, cv_col]
            r = i + 1
        else
            break
        end
    end
    return r
end

function _vecm_rank_zero(
    Y::Matrix{T},
    p::Int,
    n::Int,
    deterministic::Union{Symbol,Int},
    joh::JohansenResult{T},
    varnames::Vector{String},
    dates::Union{Nothing,Vector{String}}=nothing,
) where {T}
    case, det_sym = _parse_deterministic(deterministic)
    # No cointegration: model in first differences
    dY = diff(Y; dims=1)
    T_obs = size(Y, 1)
    T_eff = T_obs - p

    dY_lags = if p > 1
        hcat([dY[(p-j):(end-j), :] for j in 1:(p-1)]...)
    else
        Matrix{T}(undef, T_eff, 0)
    end
    dY_eff = dY[p:end, :]

    # When r == 0 there is no cointegrating relation, so restricted deterministics
    # (Case 2 restricted constant α·ρ and Case 4 restricted trend α·τ_c) vanish identically.
    has_const = case ∈ (3, 4, 5)
    has_trend = case == 5

    RHS = dY_lags
    if has_const
        RHS = isempty(RHS) ? ones(T, T_eff, 1) : hcat(RHS, ones(T, T_eff))
    end
    if has_trend
        RHS = hcat(RHS, T.(1:T_eff))
    end

    if isempty(RHS) || size(RHS, 2) == 0
        U = copy(dY_eff)
        mu = zeros(T, n)
        trend_vec = zeros(T, n)
        Gamma = Matrix{T}[]
    else
        T_eff > size(RHS, 2) || throw(ArgumentError(
            "Underdetermined rank-0 VECM: T_eff=$T_eff must exceed RHS column count $(size(RHS, 2))."))
        B_full = robust_inv(RHS'RHS) * (RHS' * dY_eff)
        U = dY_eff - RHS * B_full

        col = 1
        Gamma = Matrix{T}[]
        for _ in 1:(p-1)
            push!(Gamma, Matrix{T}(B_full[col:col+n-1, :]'))
            col += n
        end

        mu = has_const ? vec(B_full[col, :]) : zeros(T, n)
        has_const && (col += 1)
        trend_vec = has_trend ? vec(B_full[col, :]) : zeros(T, n)
    end

    Sigma = (U'U) / T_eff
    log_det = logdet_safe(Sigma)
    k_total = _vecm_n_params(n, p, 0, case)
    loglik = -T(T_eff * n / 2) * log(T(2π)) - T(T_eff / 2) * log_det - T(T_eff * n / 2)
    aic_val = log_det + 2 * k_total / T_eff
    bic_val = log_det + k_total * log(T_eff) / T_eff
    hqic_val = log_det + 2 * k_total * log(log(T_eff)) / T_eff

    return VECMModel{T}(
        Y, p, 0,
        zeros(T, n, 0), zeros(T, n, 0), zeros(T, n, n),
        Gamma, mu, U, Sigma,
        aic_val, bic_val, hqic_val, loglik,
        det_sym, :johansen, joh, varnames, dates, trend_vec,
    )
end

function _estimate_vecm_engle_granger(
    Y::Matrix{T},
    p::Int,
    deterministic::Union{Symbol,Int},
    rank_input::Union{Symbol,Int},
    varnames::Vector{String},
    dates::Union{Nothing,Vector{String}}=nothing,
) where {T}
    case, det_sym = _parse_deterministic(deterministic)
    T_obs, n = size(Y)
    n < 2 && throw(ArgumentError("Engle-Granger requires at least 2 variables"))

    r = rank_input === :auto ? 1 : rank_input::Int
    r != 1 && throw(ArgumentError("Engle-Granger method only supports rank=1"))

    has_coint_const = case ∈ (2, 3, 4, 5)
    has_unr_const = case ∈ (3, 4, 5)
    has_coint_trend = case ∈ (4, 5)
    has_unr_trend = case == 5

    # Step 1: Static OLS cointegrating regression (Y₁ on Y₂,...,Yₙ)
    y_dep = Y[:, 1]
    x_regs = if has_coint_const && has_coint_trend
        hcat(ones(T, T_obs), T.(1:T_obs), Y[:, 2:end])
    elseif has_coint_const
        hcat(ones(T, T_obs), Y[:, 2:end])
    else
        Matrix{T}(Y[:, 2:end])
    end
    beta_ols = _singular_guard(
        () -> x_regs \ y_dep,
        x_regs,
        "estimate_vecm",
        "cointegrating regression design matrix is singular",
    )
    resid_coint = y_dep - x_regs * beta_ols
    c0 = has_coint_const ? beta_ols[1] : zero(T)
    tau0 = has_coint_trend ? beta_ols[2] : zero(T)
    slope_start = 1 + (has_coint_const ? 1 : 0) + (has_coint_trend ? 1 : 0)

    # Cointegrating vector: [1, -β₂, ..., -βₙ] (normalized on first variable)
    # Note: resid_coint = β' Y - c0 (- tau0 * t under Case 4).
    beta = Matrix{T}(undef, n, 1)
    beta[1, 1] = one(T)
    beta[2:end, 1] = -beta_ols[slope_start:end]

    # Step 2: Estimate VECM with estimated ECM term
    dY = diff(Y; dims=1)
    T_eff = T_obs - p

    ecm = resid_coint[p:end-1]  # ECM_{t-1} = β' Y_{t-1} - c0 (- tau0 * (p - 1 + t_eff))
    dY_eff = dY[p:end, :]

    dY_lags = if p > 1
        hcat([dY[(p-j):(end-j), :] for j in 1:(p-1)]...)
    else
        Matrix{T}(undef, T_eff, 0)
    end

    RHS = reshape(ecm, :, 1)
    if size(dY_lags, 2) > 0
        RHS = hcat(RHS, dY_lags)
    end
    if has_unr_const
        RHS = hcat(RHS, ones(T, T_eff))
    end
    if has_unr_trend
        RHS = hcat(RHS, T.(1:T_eff))
    end

    T_eff > size(RHS, 2) || throw(ArgumentError(
        "Underdetermined Engle-Granger VECM: T_eff=$T_eff must exceed RHS column count $(size(RHS, 2))."))
    B_full = robust_inv(RHS' * RHS) * (RHS' * dY_eff)
    U = dY_eff - RHS * B_full

    # Extract alpha (adjustment speeds)
    alpha = Matrix{T}(B_full[1:1, :]')  # n × 1

    col = 2
    Gamma = Matrix{T}[]
    for _ in 1:(p-1)
        push!(Gamma, Matrix{T}(B_full[col:col+n-1, :]'))
        col += n
    end

    # Preserve cointegrating intercept c0 (and Case 4 restricted trend tau0):
    # At row k ∈ 1:T_eff, t-1 = (p - 1) + k, so α(β'Y_{t-1} - c0 - tau0*(p-1+k)) + μ_step2
    # = α β' Y_{t-1} + (μ_step2 - α*(c0 + tau0*(p-1))) + (-α*tau0)*k.
    mu_step2 = has_unr_const ? vec(B_full[col, :]) : zeros(T, n)
    mu = mu_step2 .- vec(alpha) .* (c0 + tau0 * T(p - 1))
    has_unr_const && (col += 1)
    trend_vec = if has_unr_trend
        vec(B_full[col, :]) .- vec(alpha) .* tau0
    elseif has_coint_trend
        -vec(alpha) .* tau0
    else
        zeros(T, n)
    end

    Pi = alpha * beta'
    Sigma = (U' * U) / T_eff

    log_det = logdet_safe(Sigma)
    k_total = _vecm_n_params(n, p, 1, case)
    loglik = -T(T_eff * n / 2) * log(T(2π)) - T(T_eff / 2) * log_det - T(T_eff * n / 2)
    aic_val = log_det + 2 * k_total / T_eff
    bic_val = log_det + k_total * log(T_eff) / T_eff
    hqic_val = log_det + 2 * k_total * log(log(T_eff)) / T_eff

    return VECMModel{T}(
        Y, p, 1, alpha, beta, Pi, Gamma, mu, U, Sigma,
        aic_val, bic_val, hqic_val, loglik,
        det_sym, :engle_granger, nothing, varnames, dates, trend_vec,
    )
end

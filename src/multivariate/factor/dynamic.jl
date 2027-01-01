# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Dynamic Factor Model with State-Space Representation.

Implements Stock & Watson (2002) dynamic factor model:
- Observation: X_t = Λ F_t + e_t
- State: F_t = Σ_i A_i F_{t-i} + η_t

Estimation methods:
- Two-step: PCA followed by VAR on factors
- EM algorithm: Maximum likelihood via Expectation-Maximization

References:
- Stock, J. H., & Watson, M. W. (2002). Forecasting using principal components from a
  large number of predictors. Journal of the American Statistical Association.
"""


# =============================================================================
# Dynamic Factor Model Type
# =============================================================================

"""
    DynamicFactorModel{T} <: AbstractFactorModel

Dynamic factor model with VAR(p) factor dynamics: ``X_t = \\Lambda F_t + e_t``, ``F_t = \\sum_{i=1}^p A_i F_{t-i} + \\eta_t``.

# Fields
- `X::Matrix{T}`: Original `T_obs × N` panel data matrix.
- `factors::Matrix{T}`: Estimated `T_obs × r` dynamic factors.
- `loadings::Matrix{T}`: Estimated `N × r` factor loading matrix.
- `A::Vector{Matrix{T}}`: Vector of `p` companion VAR coefficient matrices (`r × r`).
- `factor_residuals::Matrix{T}`: Factor transition residuals (`(T_obs - p) × r`).
- `Sigma_eta::Matrix{T}`: Factor innovation covariance matrix (`r × r`).
- `Sigma_e::Matrix{T}`: Idiosyncratic error covariance matrix (`N × N`).
- `eigenvalues::Vector{T}`: Eigenvalues from initial PCA extraction.
- `explained_variance::Vector{T}`: Share of variance explained by each factor.
- `cumulative_variance::Vector{T}`: Cumulative share of variance explained.
- `r::Int`: Number of dynamic factors.
- `p::Int`: VAR lag order for factor dynamics.
- `method::Symbol`: Estimation method (`:two_step` or `:em`).
- `standardized::Bool`: Whether input data were standardized prior to estimation.
- `converged::Bool`: Convergence indicator (always `true` for `:two_step`).
- `iterations::Int`: Number of iterations completed.
- `loglik::T`: Maximized Kalman log-likelihood.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct DynamicFactorModel{T<:AbstractFloat} <: AbstractFactorModel
    X::Matrix{T}
    factors::Matrix{T}
    loadings::Matrix{T}
    A::Vector{Matrix{T}}
    factor_residuals::Matrix{T}
    Sigma_eta::Matrix{T}
    Sigma_e::Matrix{T}
    eigenvalues::Vector{T}
    explained_variance::Vector{T}
    cumulative_variance::Vector{T}
    r::Int
    p::Int
    method::Symbol
    standardized::Bool
    converged::Bool
    iterations::Int
    loglik::T
    dates::Union{Nothing,Vector{String}}
end

DynamicFactorModel{T}(X, factors, loadings, A, factor_residuals, Sigma_eta, Sigma_e,
                      eigenvalues, explained_variance, cumulative_variance,
                      r, p, method, standardized, converged, iterations, loglik) where {T<:AbstractFloat} =
    DynamicFactorModel{T}(X, factors, loadings, A, factor_residuals, Sigma_eta, Sigma_e,
                          eigenvalues, explained_variance, cumulative_variance,
                          r, p, method, standardized, converged, iterations, loglik, nothing)

# =============================================================================
# Dynamic Factor Model Estimation
# =============================================================================

"""
    estimate_dynamic_factors(X, r, p; method=:two_step, standardize=true, max_iter=100, tol=1e-6)

Estimate dynamic factor model with VAR(p) factor dynamics.

# Arguments
- `X`: Data matrix (T × N)
- `r`: Number of factors
- `p`: Number of lags in factor VAR

# Keyword Arguments
- `method::Symbol=:two_step`: Estimation method (:two_step or :em)
- `standardize::Bool=true`: Standardize data
- `max_iter::Int=100`: Maximum EM iterations (if method=:em)
- `tol::Float64=1e-6`: Convergence tolerance (if method=:em)
- `diagonal_idio::Bool=true`: Assume diagonal idiosyncratic covariance
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
`DynamicFactorModel` with factors, loadings, VAR coefficients, and diagnostics.

# Examples
```julia
dfm = estimate_dynamic_factors(X, 3, 2)  # 3 factors, VAR(2)
forecast(dfm, 12)  # 12-step ahead forecast
```
"""
function estimate_dynamic_factors(X::AbstractMatrix{T}, r::Int, p::Int;
    method::Symbol=:two_step, standardize::Bool=true, max_iter::Int=100,
    tol::Real=1e-6, diagonal_idio::Bool=true,
    dates::Union{Nothing,AbstractVector}=nothing
) where {T<:AbstractFloat}

    T_obs, N = size(X)
    validate_dynamic_factor_inputs(T_obs, N, r, p)
    validate_option(method, "method", (:two_step, :em))
    dts = _coerce_model_dates(dates; len=T_obs)

    res = method == :two_step ?
        _estimate_dfm_twostep(X, r, p; standardize, diagonal_idio) :
        _estimate_dfm_em(X, r, p; standardize, max_iter, tol, diagonal_idio)
    return dts === nothing ? res : _attach_dates(res, dts)
end

@float_fallback estimate_dynamic_factors X

function Base.show(io::IO, m::DynamicFactorModel{T}) where {T}
    Tobs, N = size(m.X)
    spec = Any[
        "Factors"        m.r;
        "Lags"           m.p;
        "Variables"      N;
        "Observations"   Tobs;
        "Method"         string(m.method);
        "Log-likelihood" _fmt(m.loglik; digits=4);
        "Converged"      m.converged ? "Yes" : "No";
        "Iterations"     m.iterations
    ]
    _pretty_table(io, spec;
        title = "Dynamic Factor Model (r=$(m.r), p=$(m.p))",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )
    # Variance explained
    n_show = min(m.r, 5)
    var_data = Matrix{Any}(undef, n_show, 3)
    for i in 1:n_show
        var_data[i, 1] = "Factor $i"
        var_data[i, 2] = _fmt_pct(m.explained_variance[i])
        var_data[i, 3] = _fmt_pct(m.cumulative_variance[i])
    end
    _pretty_table(io, var_data;
        title = "Variance Explained",
        column_labels = ["", "Variance", "Cumulative"],
        alignment = [:l, :r, :r],
    )
end

# =============================================================================
# Two-Step Estimation
# =============================================================================

"""Two-step estimation: PCA for factors, then VAR on extracted factors."""
function _estimate_dfm_twostep(X::AbstractMatrix{T}, r::Int, p::Int;
    standardize::Bool=true, diagonal_idio::Bool=true
) where {T<:AbstractFloat}

    T_obs, N = size(X)
    static = estimate_factors(X, r; standardize)
    F, Λ = static.factors, static.loadings

    # Estimate VAR on factors (preserving intercept when unstandardized and input precision T)
    var_model = estimate_var(F, p; check_stability=false)
    c_var = Vector{T}(var_model.B[1, :])
    A = [Matrix{T}(var_model.B[(2+(lag-1)*r):(1+lag*r), :]') for lag in 1:p]
    factor_residuals = Matrix{T}(var_model.U)
    Sigma_eta = Matrix{T}(var_model.Sigma)

    # Idiosyncratic covariance
    X_proc = standardize ? _standardize(X) : X
    e = X_proc - F * Λ'
    Sigma_e = Matrix{T}(diagonal_idio ? diagm(vec(var(e, dims=1))) : (e'e) / T_obs)
    min_eig_e = minimum(eigvals(Symmetric(Sigma_e)))
    min_eig_e < T(1e-8) && (Sigma_e = Sigma_e + (T(1e-8) - min_eig_e) * I(N))

    c_state = standardize ? nothing : c_var
    a1_init = _dfm_initial_state_mean(F, r, p, standardize)
    loglik = T(_compute_dfm_loglikelihood(X, Λ, A, Sigma_eta, Sigma_e, r, p, standardize;
                                          c=c_state, a0=a1_init, predict_first=false))
    _dfm_check_boundary_roots("estimate_dynamic_factors", A, r, p)

    DynamicFactorModel{T}(Matrix{T}(X), Matrix{T}(F), Matrix{T}(Λ), A, factor_residuals, Sigma_eta, Sigma_e,
        Vector{T}(static.eigenvalues), Vector{T}(static.explained_variance),
        Vector{T}(static.cumulative_variance),
        r, p, :two_step, standardize, true, 1, loglik)
end

"""Construct initial companion state mean `a1` of length `r*p`."""
function _dfm_initial_state_mean(F::AbstractMatrix{T}, r::Int, p::Int, standardize::Bool) where {T<:AbstractFloat}
    state_dim = r * p
    standardize && return zeros(T, state_dim)
    μ_F = vec(mean(F; dims=1))
    a1 = Vector{T}(undef, state_dim)
    for lag in 1:p
        a1[((lag - 1) * r + 1):(lag * r)] = μ_F
    end
    a1
end

"""Recover factor VAR intercept `c` from stored factors, transition matrices, and residuals."""
function _dfm_factor_intercept(m::DynamicFactorModel{T}) where {T<:AbstractFloat}
    r, p = m.r, m.p
    T_obs = size(m.factors, 1)
    T_eff = T_obs - p
    (T_eff <= 0 || size(m.factor_residuals, 1) != T_eff) && return zeros(T, r)
    c = zeros(T, r)
    @inbounds for t in (p + 1):T_obs
        for j in 1:r
            val = m.factors[t, j] - m.factor_residuals[t - p, j]
            for lag in 1:p
                val -= dot(@view(m.A[lag][j, :]), @view(m.factors[t - lag, :]))
            end
            c[j] += val
        end
    end
    c ./= T(T_eff)
    c
end

# =============================================================================
# EM Algorithm Estimation
# =============================================================================

"""EM algorithm for maximum likelihood estimation."""
function _estimate_dfm_em(X::AbstractMatrix{T}, r::Int, p::Int;
    standardize::Bool=true, max_iter::Int=100, tol::Real=1e-6, diagonal_idio::Bool=true
) where {T<:AbstractFloat}

    T_obs, N = size(X)
    state_dim = r * p
    Y = standardize ? _standardize(X) : copy(X)

    # Initialize from two-step
    init = _suppress_warnings(() -> _estimate_dfm_twostep(X, r, p; standardize, diagonal_idio))
    Λ, A, Sigma_eta, Sigma_e = copy(init.loadings), deepcopy(init.A), copy(init.Sigma_eta), copy(init.Sigma_e)
    include_intercept = !standardize
    c_state = include_intercept ? _dfm_factor_intercept(init) : nothing

    # Fix initial state prior covariance P1 at the initial unconditional covariance so
    # complete-data Q(θ | θ^(k)) separates cleanly across (a1, P1), (A, c, Σ_η), and (Λ, Σ_e),
    # guaranteeing exact EM log-likelihood monotonicity across iterations.
    T_init = zeros(T, state_dim, state_dim)
    for lag in 1:p
        T_init[1:r, ((lag - 1) * r + 1):(lag * r)] = A[lag]
    end
    p > 1 && (T_init[(r + 1):state_dim, 1:(state_dim - r)] = I(state_dim - r))
    Q_init = zeros(T, state_dim, state_dim); Q_init[1:r, 1:r] = Sigma_eta
    P1_fixed = _compute_unconditional_covariance(T_init, Q_init, state_dim)
    a1_cur = _dfm_initial_state_mean(init.factors, r, p, standardize)

    prev_loglik, converged, iter = T(-Inf), false, 0

    for iteration in 1:max_iter
        iter = iteration
        # E-step: Kalman smoother
        F_smooth, P_smooth, Pt_smooth, loglik = _kalman_smoother_dfm(
            Y, Λ, A, Sigma_eta, Sigma_e, r, p;
            c=c_state, a0=a1_cur, P0=P1_fixed, predict_first=false)

        # Check convergence
        abs(loglik - prev_loglik) < tol * max(abs(prev_loglik), one(T)) && iteration > 1 && (converged = true; break)
        prev_loglik = loglik

        # M-step: Update parameters
        Λ, A, c_new, Sigma_eta, Sigma_e = _em_mstep_full(
            Y, F_smooth, P_smooth, Pt_smooth, r, p, diagonal_idio;
            include_intercept=include_intercept)
        if include_intercept
            c_state = c_new
            a1_cur = Vector{T}(F_smooth[1, :])
        end
    end

    # Final smoother pass
    F_smooth, P_smooth, _, loglik = _kalman_smoother_dfm(
        Y, Λ, A, Sigma_eta, Sigma_e, r, p;
        c=c_state, a0=a1_cur, P0=P1_fixed, predict_first=false)
    F = F_smooth[:, 1:r]

    # Compute factor residuals (centered around intercept c_state when unstandardized)
    T_eff = T_obs - p
    factor_residuals = zeros(T, T_eff, r)
    c_eff = c_state === nothing ? zeros(T, r) : c_state
    for t in (p+1):T_obs
        pred = copy(c_eff)
        for lag in 1:p
            pred .+= A[lag] * @view(F[t - lag, :])
        end
        factor_residuals[t - p, :] = @view(F[t, :]) .- pred
    end

    # Eigenvalues and share of total panel variance explained by common component F * Λ'
    Σ_F = (F' * F) / T(T_obs)
    L_F = safe_cholesky(Symmetric((Σ_F + Σ_F') / T(2)); silent=true)
    M_common = L_F' * (Λ' * Λ) * L_F
    λ = sort(max.(eigvals(Symmetric((M_common + M_common') / T(2))), zero(T)), rev=true)
    total_panel_var = max(sum(abs2, Y) / T(T_obs), eps(T))
    full_λ = zeros(T, N); full_λ[1:r] = λ
    expl = λ ./ total_panel_var
    full_expl = zeros(T, N); full_expl[1:r] = expl
    cumul = min.(cumsum(expl), one(T))
    full_cumul = zeros(T, N); full_cumul[1:r] = cumul
    r < N && (full_cumul[(r + 1):end] .= cumul[r])

    converged || _warn_nonconvergence("estimate_dynamic_factors", iter, max_iter; metric=loglik)
    _dfm_check_boundary_roots("estimate_dynamic_factors", A, r, p)

    DynamicFactorModel{T}(Matrix{T}(X), Matrix{T}(F), Matrix{T}(Λ), A, factor_residuals, Sigma_eta, Sigma_e,
        full_λ, full_expl, full_cumul, r, p, :em, standardize, converged, iter, T(loglik))
end

# =============================================================================
# EM M-Step
# =============================================================================

"""M-step: update loadings, VAR coefficients, optional intercept, and covariances."""
function _em_mstep_full(Y::AbstractMatrix{T}, F_smooth::AbstractMatrix{T}, P_smooth::AbstractArray{T,3},
    Pt_smooth::AbstractArray{T,3}, r::Int, p::Int, diagonal_idio::Bool;
    include_intercept::Bool=false
) where {T<:AbstractFloat}

    T_obs, N = size(Y)
    state_dim = r * p

    # Update loadings: Λ = (Σ Y_t F_t') * (Σ F_t F_t' + P_t)^{-1}
    sum_yF = zeros(T, N, r)
    sum_FF = zeros(T, r, r)
    for t in 1:T_obs
        ft = @view F_smooth[t, 1:r]
        yt = @view Y[t, :]
        sum_yF .+= yt * ft'
        sum_FF .+= ft * ft' + @view(P_smooth[t, 1:r, 1:r])
    end
    Λ = sum_yF * robust_inv(Symmetric((sum_FF + sum_FF') / T(2)))

    # Update VAR coefficients (and intercept when unstandardized) over all T_obs - 1 transitions t = 2:T_obs
    T_eff = T_obs - 1
    if include_intercept
        reg_dim = state_dim + 1
        sum_F_Z = zeros(T, r, reg_dim)
        sum_Z_Z = zeros(T, reg_dim, reg_dim)
        for t in 2:T_obs
            ft = @view F_smooth[t, 1:r]
            am1 = @view F_smooth[t - 1, :]
            sum_F_Z[:, 1] .+= ft
            sum_F_Z[:, 2:reg_dim] .+= ft * am1' + @view(Pt_smooth[t - 1, 1:r, :])
            sum_Z_Z[1, 1] += one(T)
            sum_Z_Z[1, 2:reg_dim] .+= am1
            sum_Z_Z[2:reg_dim, 1] .+= am1
            sum_Z_Z[2:reg_dim, 2:reg_dim] .+= am1 * am1' + @view(P_smooth[t - 1, :, :])
        end
        B_full = sum_F_Z * robust_inv(Symmetric((sum_Z_Z + sum_Z_Z') / T(2)))
        c_new = Vector{T}(B_full[:, 1])
        A_stacked = Matrix{T}(B_full[:, 2:reg_dim])
    else
        sum_F_Fminus = zeros(T, r, state_dim)
        sum_Fminus_Fminus = zeros(T, state_dim, state_dim)
        for t in 2:T_obs
            ft = @view F_smooth[t, 1:r]
            am1 = @view F_smooth[t - 1, :]
            sum_F_Fminus .+= ft * am1' + @view(Pt_smooth[t - 1, 1:r, :])
            sum_Fminus_Fminus .+= am1 * am1' + @view(P_smooth[t - 1, :, :])
        end
        c_new = zeros(T, r)
        A_stacked = sum_F_Fminus * robust_inv(Symmetric((sum_Fminus_Fminus + sum_Fminus_Fminus') / T(2)))
    end
    A = [Matrix{T}(A_stacked[:, ((lag - 1) * r + 1):(lag * r)]) for lag in 1:p]

    # Exact Shumway-Stoffer M-step for state innovation covariance:
    # E[η_t η_t' | Y] = η̂_t η̂_t' + P_{t|T}^{1:r,1:r} - A P_{t,t-1|T}' - P_{t,t-1|T} A' + A P_{t-1|T} A'
    sum_eta = zeros(T, r, r)
    for t in 2:T_obs
        ft = @view F_smooth[t, 1:r]
        am1 = @view F_smooth[t - 1, :]
        eta = ft - c_new - A_stacked * am1
        Pt_cross = @view Pt_smooth[t - 1, 1:r, :]
        cross = A_stacked * Pt_cross'
        P_prev = @view P_smooth[t - 1, :, :]
        sum_eta .+= eta * eta' + @view(P_smooth[t, 1:r, 1:r]) - cross - cross' + A_stacked * P_prev * A_stacked'
    end
    Sigma_eta = (sum_eta + sum_eta') / (2 * T_eff)
    min_eig = minimum(eigvals(Symmetric(Sigma_eta)))
    min_eig < T(1e-8) && (Sigma_eta += (T(1e-8) - min_eig) * I(r))

    # Update idiosyncratic covariance
    sum_ee = zeros(T, N, N)
    for t in 1:T_obs
        ft = @view F_smooth[t, 1:r]
        e = @view(Y[t, :]) - Λ * ft
        sum_ee .+= e * e' + Λ * @view(P_smooth[t, 1:r, 1:r]) * Λ'
    end
    Sigma_e = diagonal_idio ? diagm(diag(sum_ee / T_obs)) : (sum_ee + sum_ee') / (2 * T_obs)
    min_eig = minimum(eigvals(Symmetric(Sigma_e)))
    min_eig < T(1e-8) && (Sigma_e += (T(1e-8) - min_eig) * I(N))

    Λ, A, c_new, Sigma_eta, Sigma_e
end

"""M-step (zero-intercept wrapper returning `(Λ, A, Sigma_eta, Sigma_e)`)."""
function _em_mstep(Y::AbstractMatrix{T}, F_smooth::AbstractMatrix{T}, P_smooth::AbstractArray{T,3},
    Pt_smooth::AbstractArray{T,3}, r::Int, p::Int, diagonal_idio::Bool
) where {T<:AbstractFloat}
    Λ, A, _, Sigma_eta, Sigma_e = _em_mstep_full(
        Y, F_smooth, P_smooth, Pt_smooth, r, p, diagonal_idio; include_intercept=false)
    Λ, A, Sigma_eta, Sigma_e
end

# =============================================================================
# Log-Likelihood
# =============================================================================

"""Compute exact marginal Kalman state-space log-likelihood depending on `(Λ, A, Sigma_eta, Sigma_e)`."""
function _compute_dfm_loglikelihood(X::AbstractMatrix{T}, Λ::AbstractMatrix{T},
    A::Vector{Matrix{T}}, Sigma_eta::AbstractMatrix{T}, Sigma_e::AbstractMatrix{T},
    r::Int, p::Int, standardize::Bool;
    c::Union{Nothing, AbstractVector{T}}=nothing,
    a0::Union{Nothing, AbstractVector{T}}=nothing,
    P0::Union{Nothing, AbstractMatrix{T}}=nothing,
    predict_first::Bool=false
) where {T<:AbstractFloat}
    Y = standardize ? _standardize(X) : X
    T_obs, N = size(Y)
    state_dim = r * p

    Z = zeros(T, N, state_dim); Z[:, 1:r] = Λ
    T_mat = zeros(T, state_dim, state_dim)
    for lag in 1:p
        T_mat[1:r, ((lag - 1) * r + 1):(lag * r)] = A[lag]
    end
    p > 1 && (T_mat[(r + 1):state_dim, 1:(state_dim - r)] = I(state_dim - r))
    Q = zeros(T, state_dim, state_dim); Q[1:r, 1:r] = Sigma_eta
    b_vec = if c === nothing
        nothing
    else
        bv = zeros(T, state_dim); bv[1:r] = c; bv
    end
    a0_use = a0 === nothing ? zeros(T, state_dim) : Vector{T}(a0)
    P0_use = P0 === nothing ? _compute_unconditional_covariance(T_mat, Q, state_dim) : Matrix{T}(P0)
    H_arg = Sigma_e isa Diagonal ? Sigma_e : Matrix{T}(Sigma_e)

    _kalman_filter!(nothing, permutedims(Y), Z, T_mat, Q, H_arg;
                    b=b_vec, a0=a0_use, P0=P0_use, scalar=false,
                    predict_first=predict_first)
end

"""Conditional measurement Gaussian log-likelihood (legacy 5-arg signature)."""
function _compute_dfm_loglikelihood(X::AbstractMatrix{T}, F::AbstractMatrix{T},
    Λ::AbstractMatrix{T}, Sigma_e::AbstractMatrix{T}, standardize::Bool
) where {T<:AbstractFloat}
    T_obs, N = size(X)
    Y = standardize ? _standardize(X) : X
    e = Y - F * Λ'

    Sigma_sym = Symmetric(Sigma_e)
    Sigma_inv = try inv(Sigma_sym) catch _err; _is_numerical_fallback_error(_err) || rethrow(_err); pinv(Sigma_sym) end

    ll = -0.5 * T_obs * N * log(2π) - 0.5 * T_obs * logdet(Sigma_sym)
    ll - 0.5 * sum(e[t, :]' * Sigma_inv * e[t, :] for t in 1:T_obs)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

"""Predicted values: F * Λ'."""
StatsAPI.predict(m::DynamicFactorModel) = m.factors * m.loadings'

"""Residuals: X - predicted."""
function StatsAPI.residuals(m::DynamicFactorModel{T}) where {T}
    fitted = predict(m)
    m.standardized ? _standardize(m.X) - fitted : m.X - fitted
end

"""R² for each variable."""
function StatsAPI.r2(m::DynamicFactorModel{T}) where {T}
    resid = residuals(m)
    X_ref = m.standardized ? _standardize(m.X) : m.X
    [max(zero(T), 1 - var(@view(resid[:, i])) / max(var(@view(X_ref[:, i])), T(1e-10)))
     for i in 1:size(m.X, 2)]
end

"""Number of observations."""
StatsAPI.nobs(m::DynamicFactorModel) = size(m.X, 1)

"""Log-likelihood of the fitted model."""
StatsAPI.loglikelihood(m::DynamicFactorModel) = m.loglik

"""Degrees of freedom: loadings + VAR dynamics + optional intercepts + factor innovation cov + idiosyncratic cov − r² rotational gauge."""
function StatsAPI.dof(m::DynamicFactorModel)
    _, N = size(m.X)
    n_idio = isdiag(m.Sigma_e) ? N : div(N * (N + 1), 2)
    n_int = m.standardized ? 0 : m.r
    N * m.r + m.r^2 * m.p + n_int + div(m.r * (m.r + 1), 2) + n_idio - m.r^2
end

"""Akaike Information Criterion."""
StatsAPI.aic(m::DynamicFactorModel) = -2m.loglik + 2dof(m)

"""Bayesian Information Criterion."""
StatsAPI.bic(m::DynamicFactorModel) = -2m.loglik + dof(m) * log(nobs(m))

# =============================================================================
# Forecasting
# =============================================================================

"""
    forecast(model::DynamicFactorModel, h; ci_method=:theoretical, conf_level=DEFAULT_CI_MACRO, n_boot=1000)

Forecast factors and observables h steps ahead.

# Arguments
- `model`: Estimated dynamic factor model
- `h`: Forecast horizon

# Keyword Arguments
- `ci_method::Symbol=:theoretical`: CI method — `:none`, `:theoretical`, `:bootstrap`, or `:simulation`
- `conf_level::Real=DEFAULT_CI_MACRO`: Confidence level for intervals (default `0.68`).
- `n_boot::Int=1000`: Bootstrap or simulation replications (for `:bootstrap` and `:simulation`).
- `rng::AbstractRNG=Random.default_rng()`: Random number generator for bootstrap or simulation draws.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.

# Returns
`FactorForecast` with factor and observable forecasts (and CIs if requested).

# Examples
```julia
fc = forecast(dfm, 12; ci_method=:theoretical)
fc.observables       # h×N matrix of forecasts
fc.observables_lower # h×N lower CI bounds
```
"""
function forecast(m::DynamicFactorModel{T}, h::Int; ci_method::Symbol=:theoretical,
    conf_level::Real=DEFAULT_CI_MACRO, n_boot::Int=1000,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)

    h < 1 && throw(ArgumentError("h must be ≥ 1"))
    _validate_conf_level(conf_level)

    ci_method ∈ (:none, :theoretical, :bootstrap, :simulation) || throw(ArgumentError("ci_method must be :none, :theoretical, :bootstrap, or :simulation"))

    r, p, T_obs, N = m.r, m.p, size(m.X, 1), size(m.X, 2)
    F_last = [m.factors[T_obs-lag+1, :] for lag in 1:p]
    c_var = m.standardized ? zeros(T, r) : _dfm_factor_intercept(m)

    # Point forecasts (preserving factor VAR intercept when unstandardized / non-zero-mean)
    F_fc, X_fc = zeros(T, h, r), zeros(T, h, N)
    for step in 1:h
        F_h = copy(c_var)
        for lag in 1:p
            F_h .+= m.A[lag] * (step - lag >= 1 ? F_fc[step - lag, :] : F_last[lag - step + 1])
        end
        F_fc[step, :] = F_h
        X_fc[step, :] = m.loadings * F_h
    end

    conf_T = T(conf_level)

    if ci_method == :none
        m.standardized && _unstandardize_point!(X_fc, m.X)
        return _build_factor_forecast(F_fc, X_fc,
            zeros(T, h, r), zeros(T, h, r), zeros(T, h, N), zeros(T, h, N),
            zeros(T, h, r), zeros(T, h, N), h, conf_T, :none; dates=m.dates)
    end

    if ci_method == :theoretical
        factor_mse = _factor_forecast_var_theoretical(m.A, m.Sigma_eta, r, p, h)
        z_val = T(quantile(Normal(), 1 - (1 - conf_level) / 2))

        F_se = Matrix{T}(undef, h, r)
        for step in 1:h
            F_se[step, :] = sqrt.(max.(diag(factor_mse[step]), zero(T)))
        end
        F_lo = F_fc .- z_val .* F_se
        F_hi = F_fc .+ z_val .* F_se

        X_se = _factor_forecast_obs_se(factor_mse, m.loadings, m.Sigma_e, h)
        X_lo = X_fc .- z_val .* X_se
        X_hi = X_fc .+ z_val .* X_se

        if m.standardized
            _unstandardize_factor_forecast!(X_fc, X_lo, X_hi, X_se, m.X)
        end
        return _build_factor_forecast(F_fc, X_fc, F_lo, F_hi, X_lo, X_hi, F_se, X_se, h, conf_T, :theoretical; dates=m.dates)
    end

    if ci_method == :bootstrap
        k_dfm = (m.method === :two_step || !m.standardized) ? (1 + r * p) : (r * p)
        Sigma_e = m.Sigma_e
        f_lo, f_hi, o_lo, o_hi, f_se, o_se = _factor_forecast_bootstrap(
            F_last, m.A, m.factor_residuals, Sigma_e, m.loadings, h, r, p, n_boot, conf_T, rng;
            c=c_var, k=k_dfm, center=true, dof_adjust=true)

        if m.standardized
            _unstandardize_factor_forecast!(X_fc, o_lo, o_hi, o_se, m.X)
        end
        return _build_factor_forecast(F_fc, X_fc, f_lo, f_hi, o_lo, o_hi, f_se, o_se, h, conf_T, :bootstrap; dates=m.dates)
    end

    # :simulation — original Monte Carlo method
    n_sim = n_boot
    L_eta = safe_cholesky(m.Sigma_eta)
    L_e = safe_cholesky(m.Sigma_e)

    F_sims, X_sims = zeros(T, n_sim, h, r), zeros(T, n_sim, h, N)
    sim_seeds = rand(rng, UInt64, n_sim)
    _parallel_for(n_sim) do sim
        local_rng = Random.Xoshiro(sim_seeds[sim])
        for step in 1:h
            F_h = copy(c_var)
            for lag in 1:p
                F_h .+= m.A[lag] * (step - lag >= 1 ? F_sims[sim, step - lag, :] : F_last[lag - step + 1])
            end
            F_sims[sim, step, :] = F_h + L_eta * randn(local_rng, T, r)
            X_sims[sim, step, :] = m.loadings * F_sims[sim, step, :] + L_e * randn(local_rng, T, N)
        end
    end

    if m.standardized
        μ, σ = vec(mean(m.X, dims=1)), max.(vec(std(m.X, dims=1)), T(1e-10))
        X_fc .= X_fc .* σ' .+ μ'
        for sim in 1:n_sim
            X_sims[sim, :, :] = X_sims[sim, :, :] .* σ' .+ μ'
        end
    end

    α_lo = (1 - conf_level) / 2
    α_hi = 1 - α_lo
    F_lo = T[quantile(F_sims[:, hh, j], α_lo) for hh in 1:h, j in 1:r]
    F_hi = T[quantile(F_sims[:, hh, j], α_hi) for hh in 1:h, j in 1:r]
    X_lo = T[quantile(X_sims[:, hh, j], α_lo) for hh in 1:h, j in 1:N]
    X_hi = T[quantile(X_sims[:, hh, j], α_hi) for hh in 1:h, j in 1:N]
    F_se = T[std(F_sims[:, hh, j]) for hh in 1:h, j in 1:r]
    X_se = T[std(X_sims[:, hh, j]) for hh in 1:h, j in 1:N]

    _build_factor_forecast(F_fc, X_fc, F_lo, F_hi, X_lo, X_hi, F_se, X_se, h, conf_T, :simulation; dates=m.dates)
end

# =============================================================================
# Model Selection
# =============================================================================

"""
    select_dynamic_factors(X, max_r, max_p; standardize=true, method=:two_step)

Select `(r, p)` via AIC/BIC grid search over factor counts `1:max_r` and VAR lag orders `1:max_p`.

# Arguments
- `X::AbstractMatrix{T}`: `T_obs × N` panel data matrix.
- `max_r::Int`: Maximum number of factors to consider.
- `max_p::Int`: Maximum factor VAR lag order to consider.

# Keyword Arguments
- `standardize::Bool=true`: Standardize panel columns before estimating each candidate model.
- `method::Symbol=:two_step`: Estimation method passed to [`estimate_dynamic_factors`](@ref) (`:two_step` or `:em`).

# Returns
Named tuple `(AIC, BIC, r_AIC, p_AIC, r_BIC, p_BIC)` containing information criterion matrices and optimal `(r, p)` selections.
"""
function select_dynamic_factors(X::AbstractMatrix{T}, max_r::Int, max_p::Int;
    standardize::Bool=true, method::Symbol=:two_step
) where {T<:AbstractFloat}
    _validate_data(X, "X")
    validate_option(method, "method", (:two_step, :em))
    T_obs, N = size(X)
    1 <= max_r <= min(T_obs, N) || throw(ArgumentError("Invalid max_r"))
    1 <= max_p < T_obs - max_r || throw(ArgumentError("Invalid max_p"))

    AIC_mat, BIC_mat = fill(T(Inf), max_r, max_p), fill(T(Inf), max_r, max_p)
    any_ok = false
    for r in 1:max_r, p in 1:max_p
        T_obs - p > 1 + r * p || continue
        try
            m = _suppress_warnings(() -> estimate_dynamic_factors(X, r, p; method, standardize))
            AIC_mat[r, p], BIC_mat[r, p] = aic(m), bic(m)
            any_ok = true
        catch _err; (_is_numerical_fallback_error(_err) || _err isa ArgumentError || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); continue; end
    end
    any_ok || throw(ArgumentError(
        "No feasible (r, p) candidate in 1:$max_r × 1:$max_p for T=$T_obs, N=$N"))

    aic_idx, bic_idx = argmin(AIC_mat), argmin(BIC_mat)
    (AIC=AIC_mat, BIC=BIC_mat, r_AIC=aic_idx[1], p_AIC=aic_idx[2], r_BIC=bic_idx[1], p_BIC=bic_idx[2])
end

function _dfm_check_boundary_roots(fn::AbstractString, A::AbstractVector{<:AbstractMatrix{T}},
                                   r::Int, p::Int) where {T<:AbstractFloat}
    p > 0 && r > 0 || return nothing
    C = zeros(T, r * p, r * p)
    for lag in 1:p
        C[1:r, ((lag - 1) * r + 1):(lag * r)] = A[lag]
    end
    p > 1 && (C[(r + 1):end, 1:(r * (p - 1))] = I(r * (p - 1)))
    all(isfinite, C) || return nothing
    max_mod = maximum(abs, eigvals(C))
    if isfinite(max_mod) && max_mod >= 0.999
        @warn "$fn: factor VAR companion matrix has maximum eigenvalue modulus $(round(max_mod; digits=5)) (>= 0.999); factor dynamics are non-stationary or near unit root."
    end
    return nothing
end

# =============================================================================
# Companion Matrix and Stationarity
# =============================================================================

"""
    companion_matrix_factors(model::DynamicFactorModel)

Construct companion matrix for factor VAR dynamics.

The companion form converts VAR(p) to VAR(1):
[F_t; F_{t-1}; ...] = C [F_{t-1}; F_{t-2}; ...] + [η_t; 0; ...]
"""
function companion_matrix_factors(m::DynamicFactorModel{T}) where {T}
    r, p = m.r, m.p
    C = zeros(T, r * p, r * p)
    for lag in 1:p
        C[1:r, ((lag-1)*r+1):(lag*r)] = m.A[lag]
    end
    p > 1 && (C[(r+1):end, 1:(r*(p-1))] = I(r * (p - 1)))
    C
end

"""
    is_stationary(model::DynamicFactorModel) -> Bool

Check if factor dynamics are stationary (max |eigenvalue| < 1).
"""
is_stationary(m::DynamicFactorModel) = maximum(abs.(eigvals(companion_matrix_factors(m)))) < 1.0

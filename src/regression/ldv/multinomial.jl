# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Multinomial logit regression estimated via Newton-Raphson MLE.

Implements the multinomial logit model:

    P(y = j | x) = exp(x' beta_j) / sum_k exp(x' beta_k)

with beta_1 = 0 (base category normalization).

Beta is a K x (J-1) matrix; coef(m) returns vec(beta) of length K(J-1).
"""


# =============================================================================
# Type Definition
# =============================================================================

"""
    MultinomialLogitModel{T} <: StatsAPI.RegressionModel

Multinomial logistic regression model estimated via maximum likelihood.

# Fields
- `y::Vector{Int}` -- dependent variable (remapped to 1:J)
- `X::Matrix{T}` -- regressor matrix (n x K, with intercept if desired)
- `beta::Matrix{T}` -- coefficient matrix (K x (J-1)), base category = 1
- `vcov_mat::Matrix{T}` -- vcov of vec(beta), K(J-1) x K(J-1)
- `fitted::Matrix{T}` -- predicted probabilities (n x J)
- `loglik::T` -- maximized log-likelihood
- `loglik_null::T` -- null model log-likelihood (constants-only): Σⱼ nⱼ·log(nⱼ/n)
- `pseudo_r2::T` -- McFadden's pseudo R-squared
- `aic::T` -- Akaike information criterion
- `bic::T` -- Bayesian information criterion
- `varnames::Vector{String}` -- coefficient names
- `categories::Vector` -- original category values
- `converged::Bool` -- whether optimization converged
- `iterations::Int` -- number of iterations performed
- `cov_type::Symbol` -- covariance estimator
- `depvar::String` -- dependent variable name

# References
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior.
  In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105-142). Academic Press.
- Train, K. E. (2009). *Discrete Choice Methods with Simulation*. 2nd ed. Cambridge Univ. Press.
"""
struct MultinomialLogitModel{T<:AbstractFloat} <: StatsAPI.RegressionModel
    y::Vector{Int}
    X::Matrix{T}
    beta::Matrix{T}        # K x (J-1)
    vcov_mat::Matrix{T}    # K(J-1) x K(J-1)
    fitted::Matrix{T}      # n x J
    loglik::T
    loglik_null::T
    pseudo_r2::T
    aic::T
    bic::T
    varnames::Vector{String}
    categories::Vector
    converged::Bool
    iterations::Int
    cov_type::Symbol
    depvar::String
end

# =============================================================================
# Softmax with log-sum-exp trick
# =============================================================================

"""
    _mlogit_probs(xi, beta, J) -> Vector{T}

Compute P(y = j | x_i) for j = 1, ..., J using softmax with log-sum-exp trick.
beta is K x (J-1); base category (j=1) has beta_1 = 0.
"""
function _mlogit_probs(xi::AbstractVector{T}, beta::Matrix{T}, J::Int) where {T<:AbstractFloat}
    K = length(xi)
    Jm1 = J - 1
    # Linear predictors: v[1] = 0 (base), v[j] = x' beta_j for j=2..J
    v = zeros(T, J)
    @inbounds for j in 1:Jm1
        s = zero(T)
        for k in 1:K
            s += xi[k] * beta[k, j]
        end
        v[j+1] = s  # category j+1 corresponds to column j of beta
    end
    # Log-sum-exp
    v_max = maximum(v)
    denom = zero(T)
    @inbounds for j in 1:J
        denom += exp(v[j] - v_max)
    end
    log_denom = v_max + log(denom)
    probs = Vector{T}(undef, J)
    eps_floor = T(1e-15)
    @inbounds for j in 1:J
        probs[j] = max(exp(v[j] - log_denom), eps_floor)
    end
    probs
end

# =============================================================================
# Log-Likelihood, Score, and Hessian
# =============================================================================

"""
    _mlogit_loglik_score_hessian(y, X, beta, J) -> (loglik, score, H)

Compute log-likelihood, score vector (K(J-1)), and analytical Hessian
for multinomial logit. The Hessian is the expected (negative) information matrix:
H = -sum_i X_i' W_i X_i, where W_i has diagonal p_j(1-p_j), off-diagonal -p_j*p_k.
"""
function _mlogit_loglik_score_hessian(
        y::Vector{Int}, X::Matrix{T}, beta::Matrix{T},
        J::Int) where {T<:AbstractFloat}
    n, K = size(X)
    Jm1 = J - 1
    P = K * Jm1  # total parameters

    loglik = zero(T)
    score = zeros(T, P)
    H = zeros(T, P, P)

    @inbounds for i in 1:n
        xi = @view X[i, :]
        probs = _mlogit_probs(xi, beta, J)
        j = y[i]

        loglik += log(probs[j])

        # Score: d logL / d beta_m = (1(y_i = m+1) - p_{m+1}) * x_i  for m=1..J-1
        # vec(beta) is ordered as [beta_1; beta_2; ... ; beta_{J-1}] where each beta_m is length K
        for m in 1:Jm1
            indicator = (j == m + 1) ? one(T) : zero(T)
            resid_m = indicator - probs[m + 1]
            offset_m = (m - 1) * K
            for k in 1:K
                score[offset_m + k] += resid_m * xi[k]
            end
        end

        # Analytical Hessian: H_{m,l} block = -sum_i x_i x_i' * w_{m,l}
        # where w_{m,m} = p_{m+1}(1 - p_{m+1}), w_{m,l} = -p_{m+1}*p_{l+1}
        for m in 1:Jm1
            offset_m = (m - 1) * K
            for l in m:Jm1
                offset_l = (l - 1) * K
                if m == l
                    w_ml = -probs[m + 1] * (one(T) - probs[m + 1])
                else
                    w_ml = probs[m + 1] * probs[l + 1]
                end
                for a in 1:K
                    for b in 1:K
                        val = w_ml * xi[a] * xi[b]
                        H[offset_m + a, offset_l + b] += val
                        if m != l
                            H[offset_l + b, offset_m + a] += val
                        end
                    end
                end
            end
        end
    end

    (loglik, score, H)
end

# =============================================================================
# Score Matrix (for sandwich covariance)
# =============================================================================

"""
    _mlogit_score_matrix(y, X, beta, J) -> Matrix{T}

Compute n x P matrix of per-observation score vectors.
"""
function _mlogit_score_matrix(
        y::Vector{Int}, X::Matrix{T}, beta::Matrix{T},
        J::Int) where {T<:AbstractFloat}
    n, K = size(X)
    Jm1 = J - 1
    P = K * Jm1

    S = zeros(T, n, P)

    @inbounds for i in 1:n
        xi = @view X[i, :]
        probs = _mlogit_probs(xi, beta, J)
        j = y[i]

        for m in 1:Jm1
            indicator = (j == m + 1) ? one(T) : zero(T)
            resid_m = indicator - probs[m + 1]
            offset_m = (m - 1) * K
            for k in 1:K
                S[i, offset_m + k] = resid_m * xi[k]
            end
        end
    end

    S
end

# =============================================================================
# Newton-Raphson Estimation
# =============================================================================

"""Lightweight log-likelihood evaluator for multinomial logit backtracking line search."""
function _mlogit_loglik_only(y::Vector{Int}, X::Matrix{T}, beta::Matrix{T},
                             J::Int) where {T<:AbstractFloat}
    n = length(y)
    ll = zero(T)
    @inbounds for i in 1:n
        probs = _mlogit_probs(@view(X[i, :]), beta, J)
        ll += log(probs[y[i]])
    end
    return ll
end

"""
    _nr_mlogit(y, X, J; max_iter=200, tol=default_abstol(T))

Safeguarded damped backtracking Newton-Raphson optimization for multinomial logit.
Uses Levenberg-Marquardt positive-definiteness damping on `-H` and monotone
step-halving backtracking line search, synchronizing `loglik` with final `beta`.
Returns `(beta, loglik, converged, iterations)`.
"""
function _nr_mlogit(y::Vector{Int}, X::Matrix{T}, J::Int;
                    max_iter::Int=200, tol::Real=default_abstol(T)) where {T<:AbstractFloat}
    n, K = size(X)
    Jm1 = J - 1
    P = K * Jm1
    tolT = T(tol)

    # Initialize beta at zero
    beta = zeros(T, K, Jm1)
    loglik_cur = _mlogit_loglik_only(y, X, beta, J)
    converged = false
    iter = 0

    for it in 1:max_iter
        iter = it
        ll_val, score, H = _mlogit_loglik_score_hessian(y, X, beta, J)
        loglik_cur = ll_val

        # Negative Hessian A = -H (PSD for MNL); apply LM damping if near-singular
        A = -T(0.5) .* (H .+ H')
        ev = eigvals(Symmetric(A))
        ev_min = minimum(ev)
        ev_max = max(maximum(ev), one(T))
        if ev_min <= T(1e-8) * ev_max
            damp = max(T(1e-6), -ev_min + T(1e-6) * ev_max)
            @inbounds for d in 1:P
                A[d, d] += damp
            end
        end
        delta = Matrix{T}(robust_inv(Hermitian(A))) * score
        if dot(score, delta) <= zero(T)
            delta = copy(score)
        end
        dnorm = norm(delta)
        if dnorm > T(50)
            delta .*= T(50) / dnorm
        end
        delta_mat = reshape(delta, K, Jm1)

        # Backtracking step-halving line search for monotone log-likelihood ascent
        s = one(T)
        accepted = false
        beta_try = similar(beta)
        ll_try = T(-Inf)
        for _ in 1:30
            @. beta_try = beta + s * delta_mat
            ll_try = _mlogit_loglik_only(y, X, beta_try, J)
            if isfinite(ll_try) && ll_try >= ll_val - T(1e-12) * (abs(ll_val) + one(T))
                accepted = true
                break
            end
            s *= T(0.5)
        end

        if accepted
            delta_ll = abs(ll_try - ll_val)
            delta_th = s * norm(delta)
            beta .= beta_try
            loglik_cur = ll_try
            if delta_ll < tolT * (abs(ll_val) + one(T)) &&
               (delta_th < sqrt(tolT) || maximum(abs, score) < sqrt(tolT) * max(one(T), T(n)))
                converged = true
                break
            end
        else
            if maximum(abs, score) <= T(1e-4) * max(one(T), T(n))
                converged = true
            end
            break
        end
    end

    (beta, loglik_cur, converged, iter)
end

# =============================================================================
# Estimation Function
# =============================================================================

# Constants-only (intercept-only) null log-likelihood. The intercept-only MLE
# probabilities equal the empirical category shares p̄ⱼ = nⱼ/n, so
# LL₀ = Σⱼ nⱼ·log(nⱼ/n) exactly (no optimization needed) — the standard McFadden
# multinomial logit baseline. `yint` is the remapped 1:J integer label vector.
function _mlogit_null_loglik(yint::Vector{Int}, J::Int, ::Type{T}) where {T<:AbstractFloat}
    n = length(yint)
    ll = zero(T)
    for j in 1:J
        n_j = count(==(j), yint)
        n_j > 0 && (ll += T(n_j) * log(T(n_j) / T(n)))
    end
    ll
end

"""
    estimate_mlogit(y, X; cov_type=:ols, varnames=nothing, clusters=nothing,
                    max_iter=200, tol=default_abstol(T), depvar="y") -> MultinomialLogitModel{T}

Estimate a multinomial logistic regression model via maximum likelihood (Newton-Raphson).

# Model
Multinomial logit: P(y = j | x) = exp(x' beta_j) / sum_k exp(x' beta_k),
with beta_1 = 0 (base category).

# Arguments
- `y::AbstractVector` -- categorical dependent variable (will be remapped to 1:J)
- `X::AbstractMatrix{T}` -- regressor matrix (n x K)

# Keyword Arguments
- `cov_type::Symbol=:ols` -- covariance estimator: `:ols` or `:mle` (MLE), `:hc0`, `:hc1` (sandwich), `:cluster`
- `varnames::Union{Nothing,Vector{String}}=nothing` -- coefficient names (auto-generated if nothing)
- `clusters::Union{Nothing,AbstractVector}=nothing` -- cluster assignments (for `:cluster`)
- `max_iter::Int=200` -- maximum Newton-Raphson iterations
- `tol::Real=default_abstol(T)` -- convergence tolerance
- `depvar::String="y"` -- dependent variable display name

# Returns
`MultinomialLogitModel{T}` with estimated coefficients and joint vcov.

# Examples
```julia
using MacroEconometricModels, Random
rng = Xoshiro(42)
n = 1000
X = [ones(n) randn(rng, n, 2)]
beta_true = [0.5 -0.3; 1.0 -0.5; -0.5 0.8]  # K=3 x (J-1)=2
V = X * beta_true
P = exp.(V) ./ (1 .+ sum(exp.(V), dims=2))
# ... generate y from probabilities
m = estimate_mlogit(y, X; varnames=["const", "x1", "x2"])
report(m)
```

# References
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior.
- Train, K. E. (2009). *Discrete Choice Methods with Simulation*. 2nd ed. Cambridge Univ. Press.
"""
function estimate_mlogit(y::AbstractVector, X::AbstractMatrix{T};
                         cov_type::Symbol=:ols,
                         varnames::Union{Nothing,Vector{String}}=nothing,
                         clusters::Union{Nothing,AbstractVector}=nothing,
                         max_iter::Int=200,
                         tol::Real=default_abstol(T),
                         depvar::String="y") where {T<:AbstractFloat}
    # ---- Input validation ----
    _validate_data(X, "X")

    n = length(y)
    K = size(X, 2)
    size(X, 1) == n || throw(ArgumentError("X must have $n rows (got $(size(X, 1)))"))

    cov_type in (:ols, :mle, :hc0, :hc1, :cluster) ||
        throw(ArgumentError("cov_type must be :ols, :mle, :hc0, :hc1, or :cluster; got :$cov_type"))

    if cov_type == :cluster
        clusters === nothing && throw(ArgumentError("clusters required for :cluster cov_type"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    # ---- Category remapping ----
    cats = sort(unique(y))
    J = length(cats)
    J >= 3 || throw(ArgumentError("Need at least 3 categories for multinomial model (got $J)"))
    Jm1 = J - 1
    P = K * Jm1
    n > P || throw(ArgumentError("Need n > K*(J-1) (n=$n, K=$K, J=$J)"))

    cat_map = Dict(cats[j] => j for j in 1:J)
    yint = [cat_map[yi] for yi in y]

    # ---- Variable names ----
    vn = something(varnames, ["x$i" for i in 1:K])
    length(vn) == K || throw(ArgumentError("varnames must have length $K"))

    Xm = Matrix{T}(X)

    # ---- Newton-Raphson estimation ----
    beta, loglik_val, converged, iterations = _nr_mlogit(
        yint, Xm, J; max_iter=max_iter, tol=T(tol))
    converged || _warn_nonconvergence("estimate_mlogit", iterations, max_iter)

    # ---- Null model log-likelihood (constants-only, standard multinomial logit) ----
    loglik_null = _mlogit_null_loglik(yint, J, T)

    # ---- McFadden pseudo R-squared ----
    pseudo_r2 = one(T) - loglik_val / loglik_null

    # ---- AIC / BIC ----
    aic_val = -2 * loglik_val + 2 * T(P)
    bic_val = -2 * loglik_val + log(T(n)) * T(P)

    # ---- Covariance matrix ----
    _, _, H = _mlogit_loglik_score_hessian(yint, Xm, beta, J)

    if cov_type === :ols || cov_type === :mle
        # Classical MLE: V = (-H)^{-1}
        vcov_mat = Matrix{T}(robust_inv(Hermitian(-H)))
    else
        # Sandwich estimator: V = (-H)^{-1} B (-H)^{-1}
        H_inv = Matrix{T}(robust_inv(Hermitian(-H)))

        S_mat = _mlogit_score_matrix(yint, Xm, beta, J)

        if cov_type === :cluster
            B, _ = _score_cluster_meat(S_mat, clusters; df_corr=true)
            vcov_mat = H_inv * B * H_inv
        else
            # HC variants
            B = S_mat' * S_mat
            if cov_type === :hc1
                B .*= T(n) / T(n - P)
            end
            vcov_mat = H_inv * B * H_inv
        end
    end

    # ---- Fitted probabilities ----
    fitted_probs = Matrix{T}(undef, n, J)
    @inbounds for i in 1:n
        fitted_probs[i, :] .= _mlogit_probs(@view(Xm[i, :]), beta, J)
    end

    # ---- Construct result ----
    MultinomialLogitModel{T}(
        yint, Xm, beta, vcov_mat, fitted_probs,
        loglik_val, loglik_null, pseudo_r2, aic_val, bic_val,
        vn, collect(cats), converged, iterations, cov_type, depvar
    )
end

# Float64 fallback
function estimate_mlogit(y::AbstractVector, X::AbstractMatrix; kwargs...)
    estimate_mlogit(y, Matrix{Float64}(X); kwargs...)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

StatsAPI.coef(m::MultinomialLogitModel) = vec(m.beta)
StatsAPI.vcov(m::MultinomialLogitModel) = m.vcov_mat
StatsAPI.nobs(m::MultinomialLogitModel) = length(m.y)
StatsAPI.dof(m::MultinomialLogitModel) = length(vec(m.beta))
StatsAPI.dof_residual(m::MultinomialLogitModel) = length(m.y) - dof(m)
StatsAPI.loglikelihood(m::MultinomialLogitModel) = m.loglik
StatsAPI.aic(m::MultinomialLogitModel) = m.aic
StatsAPI.bic(m::MultinomialLogitModel) = m.bic
StatsAPI.islinear(::MultinomialLogitModel) = false
StatsAPI.predict(m::MultinomialLogitModel) = m.fitted

function StatsAPI.stderror(m::MultinomialLogitModel{T}) where {T}
    sqrt.(max.(diag(m.vcov_mat), zero(T)))
end

function StatsAPI.confint(m::MultinomialLogitModel{T}; level::Real=DEFAULT_CI_MICRO) where {T}
    lv = _validate_conf_level(level)
    se_all = stderror(m)
    theta = vec(m.beta)
    crit = T(_conf_z(lv))
    hcat(theta .- crit .* se_all, theta .+ crit .* se_all)
end

"""
    residuals(m::MultinomialLogitModel; kind=:response) -> Matrix{T}

Residual matrix (`n x J`, one column per alternative) for a multinomial logit model.

Unlike [`LogitModel`](@ref)/[`ProbitModel`](@ref), which return a length-`n` vector of
deviance residuals, a `J`-alternative response has `J` residuals per observation, so this
returns a matrix. There is no meaningful length-`n` scalar residual for an unordered
response — the score is `X'(D - P)` per alternative, so the `:response` residuals below
*are* the generalized residuals, one column per alternative.

`kind` selects `:response` (default, `dᵢⱼ - P̂ᵢⱼ`, rows summing to zero), `:pearson`
(`rᵢⱼ / sqrt(P̂ᵢⱼ(1-P̂ᵢⱼ))`), or `:deviance` (sum of squares equals `-2·loglik`).

# References
- Agresti, A. (2002). *Categorical Data Analysis*. 2nd ed. Wiley, ch. 7.
"""
StatsAPI.residuals(m::MultinomialLogitModel{T}; kind::Symbol=:response) where {T} =
    _category_residuals(m.y, m.fitted, kind)

# =============================================================================
# Predict (out-of-sample)
# =============================================================================

"""
    StatsAPI.predict(m::MultinomialLogitModel{T}, X_new::AbstractMatrix) -> Matrix{T}

Predict category probabilities for new data from a multinomial logit model.

Returns an n_new x J probability matrix where each row sums to 1.
"""
function StatsAPI.predict(m::MultinomialLogitModel{T}, X_new::AbstractMatrix) where {T<:AbstractFloat}
    K = size(m.X, 2)
    size(X_new, 2) == K ||
        throw(ArgumentError("X_new must have $K columns (got $(size(X_new, 2)))"))
    Xm = Matrix{T}(X_new)
    n_new = size(Xm, 1)
    J = size(m.fitted, 2)
    probs = Matrix{T}(undef, n_new, J)
    @inbounds for i in 1:n_new
        probs[i, :] .= _mlogit_probs(@view(Xm[i, :]), m.beta, J)
    end
    probs
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::MultinomialLogitModel{T};
                   conf_level::Real=DEFAULT_CI_MICRO) where {T}
    n = nobs(m)
    K = size(m.X, 2)
    J = size(m.fitted, 2)
    Jm1 = J - 1
    banner = m.converged ? nothing :
        "Warning: Convergence not achieved after $(m.iterations) iterations."

    slope_cols = Int[j for j in 1:K
                     if let c = @view m.X[:, j]; isempty(c) || !all(==(first(c)), c) end]
    df_m = length(slope_cols) * Jm1
    chi_lbl, chi_val, chi_p = if df_m == 0
        ("LR χ²(0)", "—", "—")
    elseif m.cov_type in (:ols, :mle)
        stat = (isfinite(m.loglik) && isfinite(m.loglik_null)) ?
               max(T(2) * (m.loglik - m.loglik_null), zero(T)) : T(NaN)
        pval = isfinite(stat) ? T(ccdf(Chisq(df_m), stat)) : T(NaN)
        ("LR χ²($df_m)", _fmt(stat), _format_pvalue(pval))
    else
        slope_idx = Int[(m_alt - 1) * K + j for m_alt in 1:Jm1 for j in slope_cols]
        b_s = vec(m.beta)[slope_idx]
        V_s = m.vcov_mat[slope_idx, slope_idx]
        stat = if !all(isfinite, b_s) || !all(isfinite, V_s) || all(iszero, V_s)
            T(NaN)
        else
            try
                max(T(dot(b_s, robust_inv(Symmetric(Matrix{T}(V_s)); silent=true) * b_s)), zero(T))
            catch _err
                _is_numerical_fallback_error(_err) || rethrow(_err)
                T(NaN)
            end
        end
        pval = isfinite(stat) ? T(ccdf(Chisq(df_m), stat)) : T(NaN)
        ("Wald χ²($df_m)", _fmt(stat), _format_pvalue(pval))
    end

    left_pairs = Pair{String,Any}[
        "Dependent variable"  => m.depvar,
        "Estimator"           => "Multinomial Logit (MLE)",
        "Cov. type"           => _label(m.cov_type),
        "Categories"          => "$J (base: $(m.categories[1]))",
        "Converged"           => _yesno(m.converged),
        "Iterations"          => m.iterations,
        "Log-likelihood"      => _fmt(m.loglik),
        "Null log-likelihood" => _fmt(m.loglik_null),
    ]
    right_pairs = Pair{String,Any}[
        "Number of obs"          => n,
        chi_lbl                  => chi_val,
        "Prob > χ²"              => chi_p,
        "Pseudo R² (McFadden)"   => _fmt(m.pseudo_r2),
        "AIC / BIC"              => "$(_fmt(m.aic)) / $(_fmt(m.bic))",
    ]
    _estimation_header(io, "Multinomial Logit Regression", left_pairs, right_pairs;
                       banner_warning=banner)

    se_all = stderror(m)

    # Per-alternative coefficient blocks
    for j in 1:Jm1
        offset = (j - 1) * K
        beta_j = m.beta[:, j]
        se_j = se_all[offset+1:offset+K]
        cat_label = string(m.categories[j + 1])
        _coef_table(io, "Alternative $cat_label (vs $(m.categories[1]))",
                    _display_intercept.(m.varnames), beta_j, se_j;
                    dist=:z, level=conf_level)
    end

    _degenerate_fit_banner(io, vec(m.beta))
    _sig_legend(io)
end

# report dispatch
report(m::MultinomialLogitModel; conf_level::Real=DEFAULT_CI_MICRO) =
    report(stdout, m; conf_level=conf_level)
report(io::IO, m::MultinomialLogitModel; conf_level::Real=DEFAULT_CI_MICRO) =
    (show(io, m; conf_level=conf_level); nothing)

# =============================================================================
# Marginal Effects (AME) for Multinomial Logit
# =============================================================================

"""
    marginal_effects(m::MultinomialLogitModel{T}; conf_level=DEFAULT_CI_MICRO) -> MultinomialMarginalEffects{T}

Compute average marginal effects (AME) for a multinomial logit model.

Returns a `MultinomialMarginalEffects{T}` containing a `K × J` matrix of AMEs
where element `(k, j)` is the average marginal effect of variable `k` on `P(y = j)`,
together with delta-method standard errors.

Formula: dP(y=j)/dx_k = p_j * (beta_{j,k} - sum_m p_m * beta_{m,k})
where beta for the base category = 0.

Key property: AMEs sum to zero across categories for each variable.

# References
- Cameron, A. C. & Trivedi, P. K. (2005). *Microeconometrics*. Cambridge University Press, ch. 15.
- Train, K. E. (2009). *Discrete Choice Methods with Simulation*. 2nd ed. Cambridge Univ. Press.
"""
function marginal_effects(m::MultinomialLogitModel{T};
                          conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    n = length(m.y)
    K = size(m.X, 2)
    J = size(m.fitted, 2)
    Jm1 = J - 1

    # Drop intercept columns — AME of a constant is not interpretable
    kinds = _me_column_kinds(m.X)
    keep = findall(!=(:intercept), kinds)
    isempty(keep) && (keep = collect(1:K))
    Kk = length(keep)

    ame = _mlogit_ame(m.beta, m.X, keep, J, kinds)
    se = _mlogit_ame_se(m, keep, ame, kinds)

    MultinomialMarginalEffects{T}(ame, se, m.varnames[keep], string.(m.categories), T(lv))
end

"""Average marginal effects for non-intercept columns `keep` of an mlogit.
Binary `{0,1}` regressors use discrete probability differences `P(y=j|x_k=1) - P(y=j|x_k=0)`."""
function _mlogit_ame(beta::Matrix{T}, X::Matrix{T}, keep::Vector{Int}, J::Int,
                     kinds::Union{Nothing,Vector{Symbol}}=nothing) where {T}
    n, K = size(X)
    Kk = length(keep)
    Jm1 = J - 1
    beta_full = zeros(T, Kk, J)
    @inbounds for j in 1:Jm1
        beta_full[:, j+1] = beta[keep, j]
    end
    ame = zeros(T, Kk, J)
    x_buf = Vector{T}(undef, K)
    @inbounds for i in 1:n
        xi = @view X[i, :]
        probs = _mlogit_probs(xi, beta, J)
        for kk in 1:Kk
            k_orig = keep[kk]
            if kinds !== nothing && kinds[k_orig] === :binary
                copyto!(x_buf, xi)
                x_buf[k_orig] = one(T)
                p1 = _mlogit_probs(x_buf, beta, J)
                x_buf[k_orig] = zero(T)
                p0 = _mlogit_probs(x_buf, beta, J)
                for j in 1:J
                    ame[kk, j] += p1[j] - p0[j]
                end
            else
                beta_bar_k = zero(T)
                for jj in 1:J
                    beta_bar_k += probs[jj] * beta_full[kk, jj]
                end
                for j in 1:J
                    ame[kk, j] += probs[j] * (beta_full[kk, j] - beta_bar_k)
                end
            end
        end
    end
    ame ./= T(n)
    ame
end

"""Delta-method SEs for mlogit AME via finite-difference Jacobian of AME(θ)."""
function _mlogit_ame_se(m::MultinomialLogitModel{T}, keep::Vector{Int},
                        ame::Matrix{T},
                        kinds::Union{Nothing,Vector{Symbol}}=nothing) where {T}
    K = size(m.X, 2)
    J = size(ame, 2)
    Jm1 = J - 1
    Kk = length(keep)
    n_free = K * Jm1
    size(m.vcov_mat, 1) == n_free || return nothing

    # Finite-difference Jacobian G: (Kk*J) × n_free over ALL free parameters —
    # the AME depends on every coefficient (intercepts included) through the
    # fitted probabilities, so the delta method must propagate the full vcov,
    # not just the covariance of the reported (non-intercept) rows.
    G = zeros(T, Kk * J, n_free)
    h = sqrt(eps(T))
    beta0 = copy(m.beta)
    ame0 = vec(ame)
    for ℓ in 1:Jm1, k in 1:K
        p = (ℓ - 1) * K + k          # vec(beta) column-major index
        β = copy(beta0)
        step = max(abs(β[k, ℓ]), one(T)) * h
        β[k, ℓ] += step
        ame_p = vec(_mlogit_ame(β, m.X, keep, J, kinds))
        G[:, p] .= (ame_p .- ame0) ./ step
    end
    V_ame = G * m.vcov_mat * G'
    reshape(sqrt.(max.(diag(V_ame), zero(T))), Kk, J)
end

# =============================================================================
# MultinomialMarginalEffects — display type for mlogit AME (S3/T167)
# =============================================================================

"""
    MultinomialMarginalEffects{T<:AbstractFloat}

Average marginal effects for a [`MultinomialLogitModel`](@ref) across all outcome categories.

# Fields
- `effects::Matrix{T}`: ``K \\times J`` matrix of average marginal effects (base category in column 1).
- `se::Union{Matrix{T},Nothing}`: ``K \\times J`` delta-method standard errors, or `nothing` if model covariance is unavailable.
- `varnames::Vector{String}`: regressor display names corresponding to rows of `effects`.
- `categories::Vector{String}`: category labels corresponding to columns of `effects`.
- `conf_level::T`: confidence level used for interval construction.
"""
struct MultinomialMarginalEffects{T<:AbstractFloat}
    effects::Matrix{T}
    se::Union{Matrix{T},Nothing}
    varnames::Vector{String}
    categories::Vector{String}
    conf_level::T
end

MultinomialMarginalEffects{T}(effects, se, varnames, categories) where {T<:AbstractFloat} =
    MultinomialMarginalEffects{T}(effects, se, varnames, categories, T(DEFAULT_CI_MICRO))

MultinomialMarginalEffects(effects::Matrix{T}, se, varnames::Vector{String},
                           categories::Vector{String}) where {T<:AbstractFloat} =
    MultinomialMarginalEffects{T}(effects, se, varnames, categories, T(DEFAULT_CI_MICRO))

"""Confidence intervals for MultinomialMarginalEffects (normal distribution; defaults to stored `conf_level`)."""
function StatsAPI.confint(me::MultinomialMarginalEffects{T};
                          level::Real=me.conf_level) where {T}
    lv = _validate_conf_level(level)
    crit = T(_conf_z(lv))
    est = vec(me.effects)
    se = me.se === nothing ? fill(T(NaN), length(est)) : vec(me.se)
    return hcat(est .- crit .* se, est .+ crit .* se)
end

function Base.show(io::IO, me::MultinomialMarginalEffects{T};
                   conf_level::Real=me.conf_level) where {T}
    K, J = size(me.effects)
    # intercept rows are already dropped at construction; keep defensive filter
    keep = findall(v -> _display_intercept(v) != _INTERCEPT_LABEL, me.varnames)
    isempty(keep) && (keep = collect(1:K))
    has_se = me.se !== nothing
    names_keep = me.varnames[keep]
    for j in 1:J
        eff_j = Vector{T}(me.effects[keep, j])
        se_j = has_se ? Vector{T}(me.se[keep, j]) : fill(T(NaN), length(keep))
        _coef_table(io, "Marginal Effects — $(me.categories[j])",
                    names_keep, eff_j, se_j;
                    coef_label="dy/dx", dist=:z, level=conf_level)
    end
    if !has_se
        _show_note(io, "Note: standard errors unavailable (model covariance missing).")
    else
        _sig_legend(io)
    end
end

"""Tidy long-format DataFrame of all `K × J` marginal effects (including category 1)."""
function long_table(me::MultinomialMarginalEffects)
    cols = _marginal_effects_long(
        me.effects, me.se, me.varnames, me.categories;
        skip_first=false, level=me.conf_level,
    )
    return DataFrame(; cols...)
end

# =============================================================================
# Hausman IIA Test
# =============================================================================

"""
    HausmanIIAResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Hausman–McFadden (1984) IIA test result for a [`MultinomialLogitModel`](@ref).

# Fields
- `statistic::T` — Hausman χ² test statistic
- `pvalue::T` — χ²(df) p-value
- `df::Int` — degrees of freedom
- `omitted_category::Any` — category omitted in the restricted model
"""
struct HausmanIIAResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    omitted_category::Any
end

StatsAPI.pvalue(r::HausmanIIAResult) = r.pvalue

function Base.show(io::IO, r::HausmanIIAResult{T}) where {T}
    rows = Any[
        "Chi-squared"      _fmt(r.statistic)
        "p-value"          _format_pvalue(r.pvalue)
        "df"               string(r.df)
        "Omitted category" string(r.omitted_category)
    ]
    _pretty_table(io, rows; title="Hausman-McFadden IIA Test",
                  column_labels=["Statistic", "Value"], alignment=[:l, :r])
end

report(r::HausmanIIAResult) = show(stdout, r)
report(io::IO, r::HausmanIIAResult) = show(io, r)

"""
    test_hausman_iia(m::MultinomialLogitModel{T}; omit_category::Int,
                     clusters=nothing) -> HausmanIIAResult{T}

Hausman–McFadden (1984) / SUEST (Weesie 1999) test of the Independence of Irrelevant
Alternatives (IIA) assumption for a multinomial logit model (`J >= 3`).

Supports omitting any category `1:J` (fitting a restricted binary logit when 2 alternatives
remain, or a restricted MNL when 3+ remain). Uses classical Hausman–McFadden covariance
`V_r - V_f` when `m.cov_type === :ols` and `V_r - V_f` is strictly positive definite, and
automatically switches to the guaranteed-PSD seemingly-unrelated-estimation (SUEST) joint
sandwich covariance when `V_r - V_f` is indefinite in finite samples or when `m.cov_type` is
robust/clustered (`:hc0`, `:hc1`, `:cluster`).

# Arguments
- `m::MultinomialLogitModel{T}` -- estimated full multinomial logit model
- `omit_category::Int` -- category to omit (1-based index into `m.categories`)
- `clusters::Union{Nothing,AbstractVector}=nothing` -- cluster IDs (required when `m.cov_type === :cluster`)

# Returns
[`HausmanIIAResult`](@ref) (`<: StatsAPI.HypothesisTest`).

# References
- Hausman, J. & McFadden, D. (1984). Specification Tests for the Multinomial
  Logit Model. *Econometrica* 52(5), 1219-1240.
- Weesie, J. (1999). Seemingly unrelated estimation and the cluster-adjusted sandwich
  estimator. *Technical Bulletin* 52, 34-47 (Reprints Vol. 9, 231-248).
"""
function test_hausman_iia(m::MultinomialLogitModel{T}; omit_category::Int,
                          clusters::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    n = length(m.y)
    J = size(m.fitted, 2)
    K = size(m.X, 2)

    1 <= omit_category <= J ||
        throw(ArgumentError("omit_category must be in 1:$J (got $omit_category)"))

    if m.cov_type === :cluster
        clusters === nothing && throw(ArgumentError(
            "clusters keyword is required for test_hausman_iia when the model was estimated with cov_type=:cluster"))
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    elseif clusters !== nothing
        length(clusters) == n || throw(ArgumentError("clusters must have length $n"))
    end

    # Subset: observations where y != omit_category
    keep_idx = findall(!=(omit_category), m.y)
    length(keep_idx) > 0 || throw(ArgumentError("No observations remain after omitting category $omit_category"))

    y_sub = m.y[keep_idx]
    X_sub = m.X[keep_idx, :]
    sub_clusters = clusters === nothing ? nothing : clusters[keep_idx]

    # Remap remaining categories to 1:J_new (allow J_new >= 2, i.e., 3-category MNL!)
    old_cats = sort(unique(y_sub))
    J_new = length(old_cats)
    J_new >= 2 || throw(ArgumentError("Need at least 2 remaining categories for restricted model (got $J_new)"))

    cat_remap = Dict(old_cats[j] => j for j in 1:J_new)
    y_new = [cat_remap[yi] for yi in y_sub]

    # Re-estimate restricted model respecting m.cov_type
    if J_new == 2
        y_bin = T.(y_new .== 2)
        m_r_bin = estimate_logit(y_bin, X_sub; cov_type=m.cov_type, clusters=sub_clusters, max_iter=200)
        beta_r_mat = reshape(Vector{T}(m_r_bin.beta), K, 1)
        V_r = Matrix{T}(m_r_bin.vcov_mat)
    else
        m_r = estimate_mlogit(y_new, X_sub; cov_type=m.cov_type, clusters=sub_clusters, max_iter=200)
        beta_r_mat = Matrix{T}(m_r.beta)
        V_r = Matrix{T}(m_r.vcov_mat)
    end

    # Build linear alignment matrix A_map mapping full vec(m.beta) -> comparable restricted-base params
    restricted_base = old_cats[1]
    comparable_cats = old_cats[2:end]
    n_compare = length(comparable_cats)
    n_params = K * n_compare

    A_map = zeros(T, n_params, K * (J - 1))
    @inbounds for (idx, cat) in enumerate(comparable_cats)
        row_off = (idx - 1) * K
        if cat > 1
            col_off = (cat - 2) * K
            for c in 1:K
                A_map[row_off + c, col_off + c] += one(T)
            end
        end
        if restricted_base > 1
            col_off_b = (restricted_base - 2) * K
            for c in 1:K
                A_map[row_off + c, col_off_b + c] -= one(T)
            end
        end
    end

    beta_f_vec = A_map * vec(m.beta)
    beta_r_vec = vec(beta_r_mat)
    d = beta_r_vec .- beta_f_vec

    # Classical Hausman V_r - V_f when cov_type is :ols/:mle and strictly PD; otherwise exact PSD SUEST
    use_classical = false
    V_use = zeros(T, n_params, n_params)
    if m.cov_type === :ols || m.cov_type === :mle
        V_f = A_map * m.vcov_mat * A_map'
        V_diff = T(0.5) .* ((V_r .- V_f) .+ (V_r .- V_f)')
        ev = eigvals(Symmetric(V_diff))
        if !isempty(ev) && minimum(ev) > sqrt(eps(T)) * max(maximum(ev), one(T))
            V_use = V_diff
            use_classical = true
        end
    end

    if !use_classical
        # SUEST joint sandwich covariance: V = Var(ψ_r - A_map ψ_f) (always PSD)
        _, _, H_f = _mlogit_loglik_score_hessian(m.y, m.X, m.beta, J)
        H_f_inv = Matrix{T}(robust_inv(Hermitian(-H_f)))
        S_f = _mlogit_score_matrix(m.y, m.X, m.beta, J)
        Psi_f = (S_f * H_f_inv) * A_map'

        _, _, H_r = _mlogit_loglik_score_hessian(y_new, X_sub, beta_r_mat, J_new)
        H_r_inv = Matrix{T}(robust_inv(Hermitian(-H_r)))
        S_r = _mlogit_score_matrix(y_new, X_sub, beta_r_mat, J_new)
        Psi_r = zeros(T, n, n_params)
        Psi_r[keep_idx, :] .= S_r * H_r_inv

        Delta = Psi_r .- Psi_f
        if m.cov_type === :cluster
            V_suest, _ = _score_cluster_meat(Delta, clusters; df_corr=true)
        else
            V_suest = Matrix{T}(Delta' * Delta)
            m.cov_type === :hc1 && (V_suest .*= T(n) / T(max(n - n_params, 1)))
        end
        V_use = T(0.5) .* (V_suest .+ V_suest')
    end

    # Symmetrically equilibrated eigendecomposition generalized inverse:
    # eliminates unit-scale conditioning artifacts and yields exact rank-adjusted df
    # when V_use is genuinely rank-deficient (Hausman-McFadden / Weesie generalized Wald).
    d_scale = Vector{T}(undef, n_params)
    active = fill(false, n_params)
    @inbounds for i in 1:n_params
        v_ii = V_use[i, i]
        if isfinite(v_ii) && v_ii > zero(T)
            d_scale[i] = one(T) / sqrt(v_ii)
            active[i] = true
        else
            d_scale[i] = zero(T)
        end
    end
    idx_act = findall(active)
    if isempty(idx_act)
        stat = zero(T)
        df_val = 0
        pval = one(T)
    else
        ds = d_scale[idx_act]
        V_eq = (ds .* V_use[idx_act, idx_act]) .* ds'
        V_eq = T(0.5) .* (V_eq .+ V_eq')
        eig_v = eigen(Symmetric(V_eq))
        lmax = maximum(eig_v.values)
        tol_v = eps(T)^(T(3) / T(4)) * max(lmax, one(T))
        d_eq = ds .* d[idx_act]
        stat_acc = zero(T)
        df_eff = 0
        @inbounds for k in eachindex(eig_v.values)
            lk = eig_v.values[k]
            if lk > tol_v
                proj = dot(@view(eig_v.vectors[:, k]), d_eq)
                stat_acc += (proj * proj) / lk
                df_eff += 1
            end
        end
        stat = max(stat_acc, zero(T))
        df_val = df_eff
        pval = df_val > 0 ? T(ccdf(Chisq(df_val), stat)) : one(T)
    end

    HausmanIIAResult{T}(stat, pval, df_val, m.categories[omit_category])
end

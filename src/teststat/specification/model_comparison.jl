# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Likelihood Ratio (LR) and Lagrange Multiplier (LM/Score) tests for nested model comparison.

The classical "trinity" of specification tests (Wald, LR, LM) provides asymptotically
equivalent tests under the null hypothesis. This module implements:

- **LR test**: Generic test for any model pair with `loglikelihood`, `dof`, `nobs`.
  LR = -2(ℓ_R - ℓ_U) ~ χ²(df) where df = dof_U - dof_R.

- **LM test**: Score-based test evaluated at the restricted model. Model-family specific
  (ARIMA, VAR, ARCH/GARCH). Uses numerical score and Hessian computation.
  LM = s'(-H)⁻¹s ~ χ²(df).

# References
- Wilks (1938). "The Large-Sample Distribution of the Likelihood Ratio."
- Neyman & Pearson (1933). "On the Problem of the Most Efficient Tests."
- Rao (1948). "Large Sample Tests of Statistical Hypotheses."
- Silvey (1959). "The Lagrangian Multiplier Test."
"""

# =============================================================================
# Result Types
# =============================================================================

"""
    LRTestResult{T} <: StatsAPI.HypothesisTest

Result from a likelihood ratio test comparing nested models.

# Fields
- `statistic::T`: LR statistic = -2(ℓ_R - ℓ_U)
- `pvalue::T`: p-value from χ²(df) distribution
- `df::Int`: Degrees of freedom (dof_U - dof_R)
- `loglik_restricted::T`: Log-likelihood of restricted model
- `loglik_unrestricted::T`: Log-likelihood of unrestricted model
- `dof_restricted::Int`: Parameters in restricted model
- `dof_unrestricted::Int`: Parameters in unrestricted model
- `nobs_restricted::Int`: Observations in restricted model
- `nobs_unrestricted::Int`: Observations in unrestricted model
"""
struct LRTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    loglik_restricted::T
    loglik_unrestricted::T
    dof_restricted::Int
    dof_unrestricted::Int
    nobs_restricted::Int
    nobs_unrestricted::Int
end

"""
    LMTestResult{T} <: StatsAPI.HypothesisTest

Result from a Lagrange multiplier (score) test comparing nested models.

# Fields
- `statistic::T`: LM statistic = s'(-H)⁻¹s
- `pvalue::T`: p-value from χ²(df) distribution
- `df::Int`: Degrees of freedom (dof_U - dof_R)
- `nobs::Int`: Number of observations
- `score_norm::T`: ‖s‖₂ diagnostic (Euclidean norm of score vector)
"""
struct LMTestResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    statistic::T
    pvalue::T
    df::Int
    nobs::Int
    score_norm::T
end

# StatsAPI interface
StatsAPI.nobs(r::LRTestResult) = r.nobs_unrestricted
StatsAPI.nobs(r::LMTestResult) = r.nobs
StatsAPI.dof(r::LRTestResult) = r.df
StatsAPI.dof(r::LMTestResult) = r.df

# =============================================================================
# Numerical Score (Central Differences)
# =============================================================================

"""Compute score vector s = -∇(negloglik) via central finite differences."""
function _numerical_score(f::Function, x::Vector{T}; eps_step::T=T(1e-5)) where {T<:AbstractFloat}
    n = length(x)
    g = Vector{T}(undef, n)
    @inbounds for i in 1:n
        ei = zeros(T, n)
        ei[i] = eps_step
        g[i] = (f(x + ei) - f(x - ei)) / (2 * eps_step)
    end
    -g  # negate: score = -∇(negloglik)
end

# =============================================================================
# LR Test — Generic
# =============================================================================

"""
    test_lr(m1, m2) -> LRTestResult

Likelihood ratio test for nested models.

Computes LR = -2(ℓ_R - ℓ_U) where the restricted model has fewer parameters.
Under H₀ (restricted model is correct), LR ~ χ²(df) where df = dof_U - dof_R.

Works for **any** two models implementing `loglikelihood`, `dof`, and `nobs`
from StatsAPI. Automatically determines which model is restricted by comparing
degrees of freedom.

# Arguments
- `m1`, `m2`: Two fitted models (order does not matter)

# Returns
[`LRTestResult`](@ref) with test statistic, p-value, and model details.

# Examples
```julia
ar2 = estimate_ar(y, 2; method=:mle)
ar4 = estimate_ar(y, 4; method=:mle)
result = test_lr(ar2, ar4)
```
"""
function test_lr(m1, m2)
    ll1, ll2 = loglikelihood(m1), loglikelihood(m2)
    d1, d2 = dof(m1), dof(m2)
    n1, n2 = nobs(m1), nobs(m2)

    T = promote_type(typeof(ll1), typeof(ll2))

    d1 == d2 && throw(ArgumentError("Models have the same number of parameters (dof=$d1); cannot determine nesting"))

    # Determine restricted vs unrestricted by dof
    if d1 < d2
        ll_R, ll_U = T(ll1), T(ll2)
        dof_R, dof_U = d1, d2
        n_R, n_U = n1, n2
    else
        ll_R, ll_U = T(ll2), T(ll1)
        dof_R, dof_U = d2, d1
        n_R, n_U = n2, n1
    end

    n_R != n_U && @warn "Models have different number of observations ($n_R vs $n_U); LR test may be unreliable"

    df = dof_U - dof_R
    LR = -2 * (ll_R - ll_U)

    if LR < zero(T)
        @warn "Negative LR statistic ($(_fmt(LR))); clamping to 0. The unrestricted model has lower likelihood than the restricted model."
        LR = zero(T)
    end

    pval = ccdf(Chisq(df), LR)

    LRTestResult{T}(LR, T(pval), df, ll_R, ll_U, dof_R, dof_U, n_R, n_U)
end

# =============================================================================
# LM Test — Internal Engine
# =============================================================================

"""Core LM test computation: score and Hessian at restricted parameters."""
function _lm_test_core(negloglik::Function, theta_embedded::Vector{T}, df::Int, n::Int) where {T<:AbstractFloat}
    # Compute score at restricted (embedded) parameters
    s = _numerical_score(negloglik, theta_embedded)
    score_norm = norm(s)

    # Compute Hessian at restricted parameters
    H = _numerical_hessian(negloglik, theta_embedded)

    # LM = s' * (-H)^{-1} * s  (H is Hessian of negloglik, so -H is neg. Hessian of loglik)
    # Since negloglik Hessian H ≈ Fisher info, we want s' * H^{-1} * s
    Hinv = robust_inv(H)
    LM = dot(s, Hinv * s)
    LM = max(LM, zero(T))

    pval = ccdf(Chisq(df), LM)

    LMTestResult{T}(LM, T(pval), df, n, score_norm)
end

# =============================================================================
# LM Test — ARIMA Family
# =============================================================================

"""Extract optimization parameters from an ARIMA-class model (converting stored AR intercept
`c = μ(1 - Σφᵢ)` into the process mean `μ` expected by `_arma_negloglik`)."""
function _arima_to_optim_params(m::AbstractARIMAModel; include_intercept::Bool=true)
    T = eltype(m.y)
    phi = m isa ARModel ? m.phi : (m isa MAModel ? T[] : m.phi)
    theta = m isa ARModel ? T[] : (m isa MAModel ? m.theta : m.theta)
    y_work = m isa ARIMAModel ? m.y_diff : m.y
    denom = one(T) - sum(phi)
    mu = include_intercept ? (abs(denom) > T(1e-10) ? m.c / denom : mean(y_work)) : zero(T)
    _pack_arma_params(mu, phi, theta; include_intercept=include_intercept, log_sigma2=log(m.sigma2))
end

"""Embed restricted ARIMA parameters into unrestricted parameter space (zero-pad)."""
function _embed_arima_params(theta_R::Vector{T}, p_R::Int, q_R::Int, p_U::Int, q_U::Int;
                             include_intercept::Bool=true) where {T}
    # Layout: ([μ], φ₁..φ_pR, θ₁..θ_qR, log(σ²))
    off = include_intercept ? 1 : 0
    phi_R = theta_R[(1 + off):(off + p_R)]
    theta_R_ma = theta_R[(1 + off + p_R):(off + p_R + q_R)]
    log_s2 = theta_R[end]

    # Zero-pad to unrestricted dimensions
    phi_U = vcat(phi_R, zeros(T, p_U - p_R))
    theta_U = vcat(theta_R_ma, zeros(T, q_U - q_R))

    if include_intercept
        return vcat(theta_R[1], phi_U, theta_U, log_s2)
    else
        return vcat(phi_U, theta_U, log_s2)
    end
end

"""LM test for SARIMA model pairs using the full multiplicative seasonal log-likelihood."""
function _lm_sarima(m_R::SARIMAModel{T}, m_U::SARIMAModel{T}) where {T}
    (m_R.d == m_U.d && m_R.D == m_U.D && m_R.s == m_U.s) ||
        throw(ArgumentError(
            "SARIMA models must share identical (d, D, s); got ($(m_R.d),$(m_R.D),$(m_R.s)) vs ($(m_U.d),$(m_U.D),$(m_U.s))"))
    p_R, q_R, P_R, Q_R = m_R.p, m_R.q, m_R.P, m_R.Q
    p_U, q_U, P_U, Q_U = m_U.p, m_U.q, m_U.P, m_U.Q
    (p_U >= p_R && q_U >= q_R && P_U >= P_R && Q_U >= Q_R &&
        (p_U > p_R || q_U > q_R || P_U > P_R || Q_U > Q_R)) ||
        throw(ArgumentError(
            "SARIMA models are not nested: restricted (p=$p_R,q=$q_R,P=$P_R,Q=$Q_R) vs unrestricted (p=$p_U,q=$q_U,P=$P_U,Q=$Q_U)"))

    y = m_R.y_diff
    length(y) == length(m_U.y_diff) && y == m_U.y_diff ||
        throw(ArgumentError("SARIMA models must be estimated on the same data"))

    has_int = !(m_R.c == zero(T) && m_U.c == zero(T))
    phi_e_R = _expand_ar(m_R.phi, m_R.Phi, m_R.s)
    denom = one(T) - sum(phi_e_R)
    mu_R = has_int ? (abs(denom) > T(1e-10) ? m_R.c / denom : mean(y)) : zero(T)

    phi_U = vcat(m_R.phi, zeros(T, p_U - p_R))
    theta_U = vcat(m_R.theta, zeros(T, q_U - q_R))
    Phi_U = vcat(m_R.Phi, zeros(T, P_U - P_R))
    Theta_U = vcat(m_R.Theta, zeros(T, Q_U - Q_R))
    theta_embedded = _pack_sarima(mu_R, phi_U, theta_U, Phi_U, Theta_U;
                                  include_intercept=has_int, log_sigma2=log(m_R.sigma2))
    negloglik = params -> _sarima_negloglik(params, y, p_U, q_U, P_U, Q_U, m_U.s;
                                            include_intercept=has_int)
    df = dof(m_U) - dof(m_R)
    _lm_test_core(negloglik, theta_embedded, df, length(y))
end

"""LM test for ARFIMA model pairs using the full fractional log-likelihood."""
function _lm_arfima(m_R::ARFIMAModel{T}, m_U::ARFIMAModel{T}) where {T}
    m_R.method == m_U.method ||
        throw(ArgumentError("ARFIMA models must use the same estimation method (got :$(m_R.method) vs :$(m_U.method))"))
    p_R, q_R = m_R.p, m_R.q
    p_U, q_U = m_U.p, m_U.q
    (p_U >= p_R && q_U >= q_R && (p_U > p_R || q_U > q_R)) ||
        throw(ArgumentError(
            "ARFIMA models are not nested: restricted (p=$p_R,q=$q_R) vs unrestricted (p=$p_U,q=$q_U)"))
    length(m_R.y) == length(m_U.y) && m_R.y == m_U.y ||
        throw(ArgumentError("ARFIMA models must be estimated on the same data"))

    phi_U = vcat(m_R.phi, zeros(T, p_U - p_R))
    theta_U = vcat(m_R.theta, zeros(T, q_U - q_R))
    pv_embedded = vcat(_arfima_xi(m_R.d), m_R.c, phi_U, theta_U)
    negloglik = pv -> _arfima_negloglik(pv, m_R.y, p_U, q_U, m_R.method)
    df = dof(m_U) - dof(m_R)
    _lm_test_core(negloglik, pv_embedded, df, length(m_R.y))
end

"""LM test for ARIMA-class model pairs."""
function _lm_arima(m_R::AbstractARIMAModel, m_U::AbstractARIMAModel)
    if (m_R isa ARFIMAModel) || (m_U isa ARFIMAModel)
        (m_R isa ARFIMAModel && m_U isa ARFIMAModel) ||
            throw(ArgumentError("Cannot run LM test comparing ARFIMAModel with $(typeof(m_R isa ARFIMAModel ? m_U : m_R)); estimate both with estimate_arfima"))
        return _lm_arfima(m_R, m_U)
    end
    if (m_R isa SARIMAModel) || (m_U isa SARIMAModel)
        (m_R isa SARIMAModel && m_U isa SARIMAModel) ||
            throw(ArgumentError("Cannot run LM test comparing SARIMAModel with $(typeof(m_R isa SARIMAModel ? m_U : m_R)); estimate both with estimate_sarima"))
        return _lm_sarima(m_R, m_U)
    end

    T = eltype(m_R.y)
    p_R, q_R = ar_order(m_R), ma_order(m_R)
    p_U, q_U = ar_order(m_U), ma_order(m_U)
    d_R, d_U = diff_order(m_R), diff_order(m_U)

    d_R != d_U && throw(ArgumentError("ARIMA models must have the same differencing order d (got d=$d_R vs d=$d_U)"))
    (p_U >= p_R && q_U >= q_R && (p_U > p_R || q_U > q_R)) ||
        throw(ArgumentError("ARIMA models are not nested: restricted (p=$p_R, q=$q_R) must satisfy " *
                            "p_R <= p_U and q_R <= q_U with at least one strict inequality (got p_U=$p_U, q_U=$q_U)"))

    # Get working series (differenced if ARIMA)
    y = m_R isa ARIMAModel ? m_R.y_diff : m_R.y

    # Verify same data
    y_U = m_U isa ARIMAModel ? m_U.y_diff : m_U.y
    length(y) == length(y_U) && y == y_U || throw(ArgumentError("Models must be estimated on the same data"))

    # Match intercept specification
    has_int = !(m_R.c == zero(T) && m_U.c == zero(T))

    # Embed restricted params into unrestricted space
    theta_R = _arima_to_optim_params(m_R; include_intercept=has_int)
    theta_embedded = _embed_arima_params(theta_R, p_R, q_R, p_U, q_U; include_intercept=has_int)

    # Negative log-likelihood in unrestricted parameterization
    negloglik = params -> _arma_negloglik(params, y, p_U, q_U; include_intercept=has_int)

    df = dof(m_U) - dof(m_R)
    _lm_test_core(negloglik, theta_embedded, df, length(y))
end

# =============================================================================
# LM Test — VAR Family
# =============================================================================

"""LM test for VAR model pairs (different lag orders)."""
function _lm_var(m_R::VARModel{T}, m_U::VARModel{T}) where {T}
    # Verify same underlying data
    m_R.Y == m_U.Y || throw(ArgumentError("VAR models must be estimated on the same data matrix Y"))

    n = nvars(m_U)
    p_U = m_U.p

    # Construct unrestricted design matrices
    Y_eff, X = construct_var_matrices(m_U.Y, p_U)
    T_eff = size(Y_eff, 1)
    k = size(X, 2)  # 1 + n * p_U

    # Embed restricted B into unrestricted space (zero-pad extra lag coefficients)
    B_embedded = zeros(T, k, n)
    k_R = size(m_R.B, 1)  # 1 + n * p_R
    B_embedded[1:k_R, :] .= m_R.B

    # Concentrated Gaussian negloglik: negloglik(vec(B))
    function negloglik(b_vec::Vector{T2}) where {T2}
        B_mat = reshape(b_vec, k, n)
        U = Y_eff - X * B_mat
        Sigma_ml = (U' * U) / T_eff
        ld = logdet_safe(Sigma_ml)
        T2(T_eff * n / 2) * log(T2(2π)) + T2(T_eff / 2) * ld + T2(T_eff * n / 2)
    end

    theta_embedded = vec(B_embedded)
    df = dof(m_U) - dof(m_R)
    _lm_test_core(negloglik, theta_embedded, df, T_eff)
end

# =============================================================================
# LM Test — Volatility Family (Natural Level-Space Score + Expected Fisher / OPG)
# =============================================================================

_vol_model_dist(m::ARCHModel) = :normal
_vol_model_dist(m::AbstractVolatilityModel) = hasproperty(m, :dist) ? m.dist : :normal
_vol_model_shape(m::ARCHModel{T}) where {T} = T(NaN)
_vol_model_shape(m::AbstractVolatilityModel) = hasproperty(m, :shape) ? m.shape : eltype(m.y)(NaN)

"""Set up natural-level-space volatility LM test (Bollerslev 1986).
Zero restrictions are embedded at exact `0.0` (never `log(param) = -30`, where the chain
rule kills the gradient) and strict component-wise nesting is enforced.
Returns `(h_fn, theta_0, dist, df)` where `h_fn(th)` returns the conditional variance
vector `h_t` at natural parameter vector `th`."""
function _setup_volatility_lm(m_R::AbstractVolatilityModel, m_U::AbstractVolatilityModel,
                              y::Vector{T}) where {T<:AbstractFloat}
    dist_R = _vol_model_dist(m_R)
    dist_U = _vol_model_dist(m_U)
    dist_R == dist_U || throw(ArgumentError(
        "Volatility models must share the same innovation distribution (got :$dist_R vs :$dist_U)"))
    dist = dist_R
    has_shape = (dist !== :normal)
    shape_tail = has_shape ? T[_vol_model_shape(m_R)] : T[]

    # ARCH(q_R) -> ARCH(q_U)
    if m_R isa ARCHModel && m_U isa ARCHModel
        q_R, q_U = m_R.q, m_U.q
        q_U > q_R || throw(ArgumentError("ARCH models are not nested: q_R=$q_R must be < q_U=$q_U"))
        theta_0 = vcat(m_R.mu, m_R.omega, m_R.alpha, zeros(T, q_U - q_R))
        h_fn = th -> _arch_filter(th[2], th[3:(2 + q_U)], (y .- th[1]) .^ 2)
        return h_fn, theta_0, dist, dof(m_U) - dof(m_R)

    # GARCH(p_R, q_R) -> GARCH(p_U, q_U)
    elseif m_R isa GARCHModel && m_U isa GARCHModel
        p_R, q_R = m_R.p, m_R.q
        p_U, q_U = m_U.p, m_U.q
        (p_U >= p_R && q_U >= q_R && (p_U > p_R || q_U > q_R)) ||
            throw(ArgumentError("GARCH models are not nested: restricted (p=$p_R, q=$q_R) vs unrestricted (p=$p_U, q=$q_U)"))
        theta_0 = vcat(m_R.mu, m_R.omega, m_R.alpha, zeros(T, q_U - q_R),
                       m_R.beta, zeros(T, p_U - p_R), shape_tail)
        h_fn = th -> _garch_filter(th[2], th[3:(2 + q_U)], th[(3 + q_U):(2 + q_U + p_U)],
                                   (y .- th[1]) .^ 2)
        return h_fn, theta_0, dist, dof(m_U) - dof(m_R)

    # ARCH(q_R) -> GARCH(p_U, q_U)
    elseif m_R isa ARCHModel && m_U isa GARCHModel
        q_R = m_R.q
        p_U, q_U = m_U.p, m_U.q
        (q_U >= q_R && p_U >= 1) ||
            throw(ArgumentError("ARCH($q_R) is not nested in GARCH($p_U, $q_U)"))
        theta_0 = vcat(m_R.mu, m_R.omega, m_R.alpha, zeros(T, q_U - q_R),
                       zeros(T, p_U), shape_tail)
        h_fn = th -> _garch_filter(th[2], th[3:(2 + q_U)], th[(3 + q_U):(2 + q_U + p_U)],
                                   (y .- th[1]) .^ 2)
        return h_fn, theta_0, dist, dof(m_U) - dof(m_R)

    # EGARCH(p_R, q_R) -> EGARCH(p_U, q_U)
    elseif m_R isa EGARCHModel && m_U isa EGARCHModel
        p_R, q_R = m_R.p, m_R.q
        p_U, q_U = m_U.p, m_U.q
        (p_U >= p_R && q_U >= q_R && (p_U > p_R || q_U > q_R)) ||
            throw(ArgumentError("EGARCH models are not nested: restricted (p=$p_R, q=$q_R) vs unrestricted (p=$p_U, q=$q_U)"))
        theta_0 = vcat(m_R.mu, m_R.omega, m_R.alpha, zeros(T, q_U - q_R),
                       m_R.gamma, zeros(T, q_U - q_R), m_R.beta, zeros(T, p_U - p_R), shape_tail)
        h_fn = th -> begin
            resid = y .- th[1]
            backcast_logh = log(max(var(resid; corrected=false), eps(T)))
            _egarch_filter(th[2], th[3:(2 + q_U)], th[(3 + q_U):(2 + 2q_U)],
                           th[(3 + 2q_U):(2 + 2q_U + p_U)], resid, backcast_logh)[1]
        end
        return h_fn, theta_0, dist, dof(m_U) - dof(m_R)

    # GJR-GARCH(p_R, q_R) -> GJR-GARCH(p_U, q_U)
    elseif m_R isa GJRGARCHModel && m_U isa GJRGARCHModel
        p_R, q_R = m_R.p, m_R.q
        p_U, q_U = m_U.p, m_U.q
        (p_U >= p_R && q_U >= q_R && (p_U > p_R || q_U > q_R)) ||
            throw(ArgumentError("GJR-GARCH models are not nested: restricted (p=$p_R, q=$q_R) vs unrestricted (p=$p_U, q=$q_U)"))
        theta_0 = vcat(m_R.mu, m_R.omega, m_R.alpha, zeros(T, q_U - q_R),
                       m_R.gamma, zeros(T, q_U - q_R), m_R.beta, zeros(T, p_U - p_R), shape_tail)
        h_fn = th -> _gjr_garch_filter(th[2], th[3:(2 + q_U)], th[(3 + q_U):(2 + 2q_U)],
                                       th[(3 + 2q_U):(2 + 2q_U + p_U)], y .- th[1])
        return h_fn, theta_0, dist, dof(m_U) - dof(m_R)

    # GARCH(p_R, q_R) -> GJR-GARCH(p_U, q_U) (gamma = 0 restriction)
    elseif m_R isa GARCHModel && m_U isa GJRGARCHModel
        p_R, q_R = m_R.p, m_R.q
        p_U, q_U = m_U.p, m_U.q
        (p_U >= p_R && q_U >= q_R && q_U >= 1) ||
            throw(ArgumentError("GARCH($p_R, $q_R) is not nested in GJR-GARCH($p_U, $q_U)"))
        theta_0 = vcat(m_R.mu, m_R.omega, m_R.alpha, zeros(T, q_U - q_R),
                       zeros(T, q_U), m_R.beta, zeros(T, p_U - p_R), shape_tail)
        h_fn = th -> _gjr_garch_filter(th[2], th[3:(2 + q_U)], th[(3 + q_U):(2 + 2q_U)],
                                       th[(3 + 2q_U):(2 + 2q_U + p_U)], y .- th[1])
        return h_fn, theta_0, dist, dof(m_U) - dof(m_R)

    else
        throw(ArgumentError("LM test not supported for $(nameof(typeof(m_R))) × $(nameof(typeof(m_U))). " *
            "Supported: ARCH×ARCH, GARCH×GARCH, ARCH×GARCH, GARCH×GJR-GARCH, EGARCH×EGARCH, GJR×GJR."))
    end
end

"""LM test for volatility model pairs in natural level parameter space using
Bollerslev (1986) Expected Fisher Information (Gaussian) or OPG (`:student_t` / `:ged`),
both guaranteed symmetric positive semidefinite even far under H₁."""
function _lm_volatility(m_R::AbstractVolatilityModel, m_U::AbstractVolatilityModel)
    T = eltype(m_R.y)
    m_R.y == m_U.y || throw(ArgumentError("Models must be estimated on the same data"))
    y = m_R.y
    n = length(y)
    h_fn, theta_0, dist, df = _setup_volatility_lm(m_R, m_U, y)
    k = length(theta_0)

    ll_contribs(th) = begin
        rsq = (y .- th[1]) .^ 2
        h = h_fn(th)
        shape = dist === :normal ? T(NaN) : th[end]
        _vol_loglik_contribs_dist(h, rsq, dist, shape)
    end

    # Central finite differences in natural parameter space (smooth at 0.0 when omega > 0)
    G = Matrix{T}(undef, n, k)
    dlogh = Matrix{T}(undef, n, k - 1)
    th_p = copy(theta_0)
    th_m = copy(theta_0)
    for j in 1:k
        step = max(T(1e-6) * abs(theta_0[j]), T(1e-6))
        if j == 2 && !(m_U isa EGARCHModel)
            # Keep omega - step strictly positive
            step = min(step, T(0.25) * max(theta_0[2], T(1e-8)))
        end
        copyto!(th_p, theta_0); th_p[j] += step
        copyto!(th_m, theta_0); th_m[j] -= step
        G[:, j] .= (ll_contribs(th_p) .- ll_contribs(th_m)) ./ (T(2) * step)
        if dist === :normal && j >= 2
            dlogh[:, j - 1] .= (log.(h_fn(th_p)) .- log.(h_fn(th_m))) ./ (T(2) * step)
        end
    end

    s = vec(sum(G; dims=1))
    score_norm = norm(s)

    Info = if dist === :normal
        # Bollerslev (1986) Expected Fisher Information: block-diagonal in mean & variance
        h0 = h_fn(theta_0)
        I_mat = zeros(T, k, k)
        I_mat[1, 1] = sum(one(T) ./ h0)
        I_mat[2:k, 2:k] .= T(0.5) .* (dlogh' * dlogh)
        I_mat
    else
        # Outer Product of Gradients (OPG), always PSD for non-normal innovations
        Matrix{T}(G' * G)
    end

    Info_inv = robust_inv(Symmetric((Info + Info') / 2))
    LM = max(dot(s, Info_inv * s), zero(T))
    pval = T(ccdf(Chisq(df), LM))
    return LMTestResult{T}(LM, pval, df, n, score_norm)
end

# =============================================================================
# LM Test — Public Interface
# =============================================================================

"""
    test_lm(m1, m2) -> LMTestResult

Lagrange multiplier (score) test for nested models.

Evaluates the score of the unrestricted log-likelihood at the restricted parameter
estimates. Under H₀, LM = s'(-H)⁻¹s ~ χ²(df) where df = dof_U - dof_R.

Automatically determines restricted/unrestricted by comparing `dof`. Dispatches
to model-family specific implementations for ARIMA, VAR, and volatility models.

# Supported model pairs
- `AbstractARIMAModel` × `AbstractARIMAModel` (same differencing order `d`)
- `VARModel` × `VARModel` (different lag orders, same data)
- `ARCHModel` × `ARCHModel`, `GARCHModel` × `GARCHModel`
- `ARCHModel` × `GARCHModel` (cross-type nesting)
- `EGARCHModel` × `EGARCHModel`, `GJRGARCHModel` × `GJRGARCHModel`

# Arguments
- `m1`, `m2`: Two fitted models from the same family (order does not matter)

# Returns
[`LMTestResult`](@ref) with test statistic, p-value, and score norm diagnostic.

# Examples
```julia
ar2 = estimate_ar(y, 2; method=:mle)
ar4 = estimate_ar(y, 4; method=:mle)
result = test_lm(ar2, ar4)
```
"""
function test_lm(m1, m2)
    d1, d2 = dof(m1), dof(m2)
    d1 == d2 && throw(ArgumentError("Models have the same number of parameters (dof=$d1); cannot determine nesting"))

    # Order: restricted has fewer dof
    m_R, m_U = d1 < d2 ? (m1, m2) : (m2, m1)

    # Dispatch by model family
    if m_R isa AbstractARIMAModel && m_U isa AbstractARIMAModel
        return _lm_arima(m_R, m_U)
    elseif m_R isa VARModel && m_U isa VARModel
        return _lm_var(m_R, m_U)
    elseif m_R isa AbstractVolatilityModel && m_U isa AbstractVolatilityModel
        return _lm_volatility(m_R, m_U)
    else
        throw(ArgumentError(
            "LM test not supported for $(nameof(typeof(m_R))) × $(nameof(typeof(m_U))). " *
            "Supported families: ARIMA, VAR, ARCH/GARCH/EGARCH/GJR-GARCH."
        ))
    end
end

# =============================================================================
# Display Methods
# =============================================================================

function Base.show(io::IO, r::LRTestResult)
    _hypothesis_test_table(io, "Likelihood Ratio Test";
        h0 = "Restricted model is adequate",
        h1 = "Unrestricted model fits significantly better",
        spec_rows = Pair{String,Any}[
            "Restricted dof" => r.dof_restricted,
            "Unrestricted dof" => r.dof_unrestricted,
            "Restricted nobs" => r.nobs_restricted,
            "Unrestricted nobs" => r.nobs_unrestricted,
        ],
        statistic = r.statistic,
        stat_label = "LR statistic",
        dist_label = "χ²($(r.df))",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => r.df,
            "Log-likelihood (restricted)" => _fmt(r.loglik_restricted; digits=4),
            "Log-likelihood (unrestricted)" => _fmt(r.loglik_unrestricted; digits=4),
        ],
        reject_direction = :greater,
    )
end

function Base.show(io::IO, r::LMTestResult)
    _hypothesis_test_table(io, "Lagrange Multiplier (Score) Test";
        h0 = "Restricted model is adequate",
        h1 = "Unrestricted model fits significantly better",
        spec_rows = Pair{String,Any}[
            "Observations" => r.nobs,
        ],
        statistic = r.statistic,
        stat_label = "LM statistic",
        dist_label = "χ²($(r.df))",
        pvalue = r.pvalue,
        extra_rows = Pair{String,Any}[
            "Degrees of freedom" => r.df,
            "Score norm (‖s‖₂)" => _fmt(r.score_norm),
        ],
        reject_direction = :greater,
    )
end

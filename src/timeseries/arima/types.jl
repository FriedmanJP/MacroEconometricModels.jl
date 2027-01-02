# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for AR, MA, ARMA, and ARIMA models.
"""


# =============================================================================
# Abstract Type
# =============================================================================

"""
    AbstractARIMAModel{T<:AbstractFloat} <: StatsAPI.RegressionModel

Abstract supertype for all univariate ARIMA-class models, parametric on the
floating-point element type `T`.

Concrete subtypes include [`ARModel`](@ref), [`MAModel`](@ref), [`ARMAModel`](@ref),
[`ARIMAModel`](@ref), [`SARIMAModel`](@ref), and [`ARFIMAModel`](@ref), which share
common `StatsAPI` accessors (`coef`, `residuals`, `fitted`, `loglikelihood`, `aic`, `bic`)
as well as [`ar_order`](@ref), [`ma_order`](@ref), and [`diff_order`](@ref).

# See Also
[`estimate_ar`](@ref), [`estimate_ma`](@ref), [`estimate_arma`](@ref), [`estimate_arima`](@ref), [`estimate_sarima`](@ref), [`estimate_arfima`](@ref)
"""
abstract type AbstractARIMAModel{T<:AbstractFloat} <: StatsAPI.RegressionModel end

# =============================================================================
# AR Model
# =============================================================================

"""
    ARModel{T} <: AbstractARIMAModel

Autoregressive AR(p) model: yₜ = c + φ₁yₜ₋₁ + ... + φₚyₜ₋ₚ + εₜ

# Fields
- `y::Vector{T}`: Original data
- `p::Int`: AR order
- `c::T`: Intercept
- `phi::Vector{T}`: AR coefficients [φ₁, ..., φₚ]
- `sigma2::T`: Innovation variance
- `residuals::Vector{T}`: Estimated residuals
- `fitted::Vector{T}`: Fitted values
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method (:ols, :mle)
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations (0 for OLS)
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `y` (`nothing` when not supplied)
"""
struct ARModel{T<:AbstractFloat} <: AbstractARIMAModel{T}
    y::Vector{T}
    p::Int
    c::T
    phi::Vector{T}
    sigma2::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
end

ARModel(y::Vector{T}, p::Int, c::T, phi::Vector{T}, sigma2::T,
        residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
        method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    ARModel{T}(y, p, c, phi, sigma2, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, nothing)

ARModel{T}(y, p, c, phi, sigma2, residuals, fitted, loglik, aic, bic,
           method, converged, iterations) where {T<:AbstractFloat} =
    ARModel{T}(y, p, c, phi, sigma2, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, nothing)

# =============================================================================
# MA Model
# =============================================================================

"""
    MAModel{T} <: AbstractARIMAModel

Moving average MA(q) model: yₜ = c + εₜ + θ₁εₜ₋₁ + ... + θqεₜ₋q

# Fields
- `y::Vector{T}`: Original data
- `q::Int`: MA order
- `c::T`: Intercept
- `theta::Vector{T}`: MA coefficients [θ₁, ..., θq]
- `sigma2::T`: Innovation variance
- `residuals::Vector{T}`: Estimated residuals
- `fitted::Vector{T}`: Fitted values
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method (:css, :mle, :css_mle)
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `y` (`nothing` when not supplied)
"""
struct MAModel{T<:AbstractFloat} <: AbstractARIMAModel{T}
    y::Vector{T}
    q::Int
    c::T
    theta::Vector{T}
    sigma2::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
end

MAModel(y::Vector{T}, q::Int, c::T, theta::Vector{T}, sigma2::T,
        residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
        method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    MAModel{T}(y, q, c, theta, sigma2, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, nothing)

MAModel{T}(y, q, c, theta, sigma2, residuals, fitted, loglik, aic, bic,
           method, converged, iterations) where {T<:AbstractFloat} =
    MAModel{T}(y, q, c, theta, sigma2, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, nothing)

# =============================================================================
# ARMA Model
# =============================================================================

"""
    ARMAModel{T} <: AbstractARIMAModel

Autoregressive moving average ARMA(p,q) model:
yₜ = c + φ₁yₜ₋₁ + ... + φₚyₜ₋ₚ + εₜ + θ₁εₜ₋₁ + ... + θqεₜ₋q

# Fields
- `y::Vector{T}`: Original data
- `p::Int`: AR order
- `q::Int`: MA order
- `c::T`: Intercept
- `phi::Vector{T}`: AR coefficients [φ₁, ..., φₚ]
- `theta::Vector{T}`: MA coefficients [θ₁, ..., θq]
- `sigma2::T`: Innovation variance
- `residuals::Vector{T}`: Estimated residuals
- `fitted::Vector{T}`: Fitted values
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method (:css, :mle, :css_mle)
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `y` (`nothing` when not supplied)
"""
struct ARMAModel{T<:AbstractFloat} <: AbstractARIMAModel{T}
    y::Vector{T}
    p::Int
    q::Int
    c::T
    phi::Vector{T}
    theta::Vector{T}
    sigma2::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
end

ARMAModel(y::Vector{T}, p::Int, q::Int, c::T, phi::Vector{T}, theta::Vector{T},
          sigma2::T, residuals::Vector{T}, fitted::Vector{T}, loglik::T,
          aic::T, bic::T, method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    ARMAModel{T}(y, p, q, c, phi, theta, sigma2, residuals, fitted, loglik,
                 aic, bic, method, converged, iterations, nothing)

ARMAModel{T}(y, p, q, c, phi, theta, sigma2, residuals, fitted, loglik,
             aic, bic, method, converged, iterations) where {T<:AbstractFloat} =
    ARMAModel{T}(y, p, q, c, phi, theta, sigma2, residuals, fitted, loglik,
                 aic, bic, method, converged, iterations, nothing)

# =============================================================================
# ARIMA Model
# =============================================================================

"""
    ARIMAModel{T} <: AbstractARIMAModel

Autoregressive integrated moving average ARIMA(p,d,q) model.
The model is fit to the d-times differenced series as ARMA(p,q).

# Fields
- `y::Vector{T}`: Original (undifferenced) data
- `y_diff::Vector{T}`: Differenced series
- `p::Int`: AR order
- `d::Int`: Integration order (number of differences)
- `q::Int`: MA order
- `c::T`: Intercept (on differenced series)
- `phi::Vector{T}`: AR coefficients
- `theta::Vector{T}`: MA coefficients
- `sigma2::T`: Innovation variance
- `residuals::Vector{T}`: Estimated residuals
- `fitted::Vector{T}`: Fitted values (on differenced series)
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `y` (`nothing` when not supplied)
"""
struct ARIMAModel{T<:AbstractFloat} <: AbstractARIMAModel{T}
    y::Vector{T}
    y_diff::Vector{T}
    p::Int
    d::Int
    q::Int
    c::T
    phi::Vector{T}
    theta::Vector{T}
    sigma2::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
end

ARIMAModel(y::Vector{T}, y_diff::Vector{T}, p::Int, d::Int, q::Int, c::T,
           phi::Vector{T}, theta::Vector{T}, sigma2::T, residuals::Vector{T},
           fitted::Vector{T}, loglik::T, aic::T, bic::T, method::Symbol,
           converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    ARIMAModel{T}(y, y_diff, p, d, q, c, phi, theta, sigma2, residuals,
                  fitted, loglik, aic, bic, method, converged, iterations, nothing)

ARIMAModel{T}(y, y_diff, p, d, q, c, phi, theta, sigma2, residuals,
              fitted, loglik, aic, bic, method, converged, iterations) where {T<:AbstractFloat} =
    ARIMAModel{T}(y, y_diff, p, d, q, c, phi, theta, sigma2, residuals,
                  fitted, loglik, aic, bic, method, converged, iterations, nothing)

# =============================================================================
# SARIMA Model
# =============================================================================

"""
    SARIMAModel{T} <: AbstractARIMAModel

Multiplicative seasonal ARIMA — SARIMA(p,d,q)(P,D,Q)ₛ:

```math
\\Phi_P(L^s)\\,\\phi_p(L)\\,(1-L)^d (1-L^s)^D y_t = \\Theta_Q(L^s)\\,\\theta_q(L)\\,\\varepsilon_t
```

The model is fit to the differenced series by expanding the seasonal and non-seasonal
polynomials into a single long ARMA; both the seasonal parameters and the expanded
coefficients are stored, the former for reporting and the latter for filtering and
forecasting.

# Fields
- `y::Vector{T}`: Original (undifferenced) data
- `y_diff::Vector{T}`: Series after `(1-L)^d (1-Lˢ)^D`
- `p`, `d`, `q`::Int: Non-seasonal AR order, differencing order, MA order
- `P`, `D`, `Q`::Int: Seasonal AR order, seasonal differencing order, seasonal MA order
- `s::Int`: Seasonal period
- `c::T`: Intercept (on the differenced series)
- `phi::Vector{T}`: Non-seasonal AR coefficients ``\\phi_1 \\dots \\phi_p``
- `theta::Vector{T}`: Non-seasonal MA coefficients ``\\theta_1 \\dots \\theta_q``
- `Phi::Vector{T}`: Seasonal AR coefficients ``\\Phi_1 \\dots \\Phi_P``
- `Theta::Vector{T}`: Seasonal MA coefficients ``\\Theta_1 \\dots \\Theta_Q``
- `phi_expanded::Vector{T}`: AR coefficients of ``\\phi_p(L)\\Phi_P(L^s)``, length ``p + Ps``
- `theta_expanded::Vector{T}`: MA coefficients of ``\\theta_q(L)\\Theta_Q(L^s)``, length ``q + Qs``
- `sigma2::T`: Innovation variance
- `residuals::Vector{T}`: Estimated residuals
- `fitted::Vector{T}`: Fitted values (on the differenced series)
- `loglik::T`, `aic::T`, `bic::T`: Log-likelihood and information criteria
- `method::Symbol`: Estimation method (`:css`, `:mle`, `:css_mle`)
- `converged::Bool`, `iterations::Int`: Optimizer diagnostics
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `y` (`nothing` when not supplied)
"""
struct SARIMAModel{T<:AbstractFloat} <: AbstractARIMAModel{T}
    y::Vector{T}
    y_diff::Vector{T}
    p::Int
    d::Int
    q::Int
    P::Int
    D::Int
    Q::Int
    s::Int
    c::T
    phi::Vector{T}
    theta::Vector{T}
    Phi::Vector{T}
    Theta::Vector{T}
    phi_expanded::Vector{T}
    theta_expanded::Vector{T}
    sigma2::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
end

SARIMAModel(y::Vector{T}, y_diff::Vector{T}, p::Int, d::Int, q::Int,
            P::Int, D::Int, Q::Int, s::Int, c::T, phi::Vector{T},
            theta::Vector{T}, Phi::Vector{T}, Theta::Vector{T},
            phi_expanded::Vector{T}, theta_expanded::Vector{T}, sigma2::T,
            residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T,
            bic::T, method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    SARIMAModel{T}(y, y_diff, p, d, q, P, D, Q, s, c, phi, theta, Phi, Theta,
                   phi_expanded, theta_expanded, sigma2, residuals, fitted,
                   loglik, aic, bic, method, converged, iterations, nothing)

SARIMAModel{T}(y, y_diff, p, d, q, P, D, Q, s, c, phi, theta, Phi, Theta,
               phi_expanded, theta_expanded, sigma2, residuals, fitted,
               loglik, aic, bic, method, converged, iterations) where {T<:AbstractFloat} =
    SARIMAModel{T}(y, y_diff, p, d, q, P, D, Q, s, c, phi, theta, Phi, Theta,
                   phi_expanded, theta_expanded, sigma2, residuals, fitted,
                   loglik, aic, bic, method, converged, iterations, nothing)

# =============================================================================
# Forecast Result
# =============================================================================

"""
    ARIMAForecast{T}

Forecast result from an ARIMA-class model.

# Fields
- `forecast::Vector{T}`: Point forecasts
- `ci_lower::Vector{T}`: Lower confidence interval bound
- `ci_upper::Vector{T}`: Upper confidence interval bound
- `se::Vector{T}`: Standard errors of forecasts
- `horizon::Int`: Forecast horizon
- `conf_level::T`: Confidence level (e.g., 0.95)
- `dates::Union{Nothing,Vector{String}}`: Optional date labels propagated from the estimated model (`nothing` when not supplied)
"""
struct ARIMAForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    se::Vector{T}
    horizon::Int
    conf_level::T
    dates::Union{Nothing,Vector{String}}
end

ARIMAForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level) where {T} =
    ARIMAForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, nothing)

ARIMAForecast(forecast::Vector{T}, ci_lower::Vector{T}, ci_upper::Vector{T}, se::Vector{T},
              horizon::Int, conf_level::T) where {T<:AbstractFloat} =
    ARIMAForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, nothing)

# =============================================================================
# Order Selection Result
# =============================================================================

"""
    ARIMAOrderSelection{T}

Result from automatic ARIMA order selection.

# Fields
- `best_p_aic::Int`: Best AR order by AIC
- `best_q_aic::Int`: Best MA order by AIC
- `best_p_bic::Int`: Best AR order by BIC
- `best_q_bic::Int`: Best MA order by BIC
- `aic_matrix::Matrix{T}`: AIC values for all (p,q) combinations
- `bic_matrix::Matrix{T}`: BIC values for all (p,q) combinations
- `best_model_aic::AbstractARIMAModel`: Fitted model with best AIC
- `best_model_bic::AbstractARIMAModel`: Fitted model with best BIC
- `criterion::Symbol`: Requested selection criterion (`:aic`, `:aicc`, or `:bic`)
- `best_p::Int`: Best AR order under `criterion`
- `best_q::Int`: Best MA order under `criterion`
- `best_model::AbstractARIMAModel`: Fitted model selected by `criterion`
- `aicc_matrix::Matrix{T}`: Corrected AIC (AICc) values for all (p,q) combinations
"""
struct ARIMAOrderSelection{T<:AbstractFloat, M<:AbstractARIMAModel}
    best_p_aic::Int
    best_q_aic::Int
    best_p_bic::Int
    best_q_bic::Int
    aic_matrix::Matrix{T}
    bic_matrix::Matrix{T}
    best_model_aic::M
    best_model_bic::M
    criterion::Symbol
    best_p::Int
    best_q::Int
    best_model::M
    aicc_matrix::Matrix{T}
end

function ARIMAOrderSelection(best_p_aic::Int, best_q_aic::Int,
                             best_p_bic::Int, best_q_bic::Int,
                             aic_matrix::Matrix{T}, bic_matrix::Matrix{T},
                             best_model_aic::M, best_model_bic::M) where {T<:AbstractFloat, M<:AbstractARIMAModel}
    ARIMAOrderSelection{T,M}(best_p_aic, best_q_aic, best_p_bic, best_q_bic,
                             aic_matrix, bic_matrix, best_model_aic, best_model_bic,
                             :bic, best_p_bic, best_q_bic, best_model_bic, copy(aic_matrix))
end

# =============================================================================
# Type Accessors
# =============================================================================

"""
    ar_order(m::AbstractARIMAModel) -> Int

Return the non-seasonal autoregressive order `p` of an ARIMA-class model (`0` for [`MAModel`](@ref)).

# Arguments
- `m::AbstractARIMAModel`: Fitted univariate AR, MA, ARMA, ARIMA, SARIMA, or ARFIMA model.

# Returns
- `Int`: Non-seasonal autoregressive lag order `p`.

# See Also
[`ma_order`](@ref), [`diff_order`](@ref)
"""
ar_order(m::ARModel) = m.p
ar_order(m::MAModel) = 0
ar_order(m::ARMAModel) = m.p
ar_order(m::ARIMAModel) = m.p
ar_order(m::SARIMAModel) = m.p

"""
    ma_order(m::AbstractARIMAModel) -> Int

Return the non-seasonal moving-average order `q` of an ARIMA-class model (`0` for [`ARModel`](@ref)).

# Arguments
- `m::AbstractARIMAModel`: Fitted univariate AR, MA, ARMA, ARIMA, SARIMA, or ARFIMA model.

# Returns
- `Int`: Non-seasonal moving-average lag order `q`.

# See Also
[`ar_order`](@ref), [`diff_order`](@ref)
"""
ma_order(m::ARModel) = 0
ma_order(m::MAModel) = m.q
ma_order(m::ARMAModel) = m.q
ma_order(m::ARIMAModel) = m.q
ma_order(m::SARIMAModel) = m.q

"""
    diff_order(m::AbstractARIMAModel) -> Real

Return the non-seasonal integration (differencing) order `d` of an ARIMA-class model (`0` for stationary `ARModel`, `MAModel`, and `ARMAModel`; fractional `T` for [`ARFIMAModel`](@ref)).

# Arguments
- `m::AbstractARIMAModel`: Fitted univariate AR, MA, ARMA, ARIMA, SARIMA, or ARFIMA model.

# Returns
- `Int` (or `T<:AbstractFloat` for [`ARFIMAModel`](@ref)): Non-seasonal integration order `d`.

# See Also
[`ar_order`](@ref), [`ma_order`](@ref)
"""
diff_order(m::ARModel) = 0
diff_order(m::MAModel) = 0
diff_order(m::ARMAModel) = 0
diff_order(m::ARIMAModel) = m.d
diff_order(m::SARIMAModel) = m.d

# =============================================================================
# StatsAPI Interface
# =============================================================================

# Number of observations
StatsAPI.nobs(m::AbstractARIMAModel) = length(m.y)

# Detect whether the model was fit with a free intercept without altering serialized struct fields.
# Every estimator sets aic = -2*loglik + 2*k with k = n_arma + (include_intercept ? 2 : 1),
# and forces c == 0 when include_intercept=false.
function _has_intercept(m::AbstractARIMAModel)
    m isa ARFIMAModel && return true
    iszero(m.c) || return true
    n_arma = m isa SARIMAModel ? (m.p + m.q + m.P + m.Q) : (ar_order(m) + ma_order(m))
    if isfinite(m.aic) && isfinite(m.loglik)
        k_est = (m.aic + 2 * m.loglik) / 2
        return k_est > n_arma + 1.5
    end
    return true
end

# Coefficients (omit fixed-zero intercept when fit with include_intercept=false)
StatsAPI.coef(m::ARModel) = _has_intercept(m) ? vcat(m.c, m.phi) : copy(m.phi)
StatsAPI.coef(m::MAModel) = _has_intercept(m) ? vcat(m.c, m.theta) : copy(m.theta)
StatsAPI.coef(m::ARMAModel) = _has_intercept(m) ? vcat(m.c, m.phi, m.theta) : vcat(m.phi, m.theta)
StatsAPI.coef(m::ARIMAModel) = _has_intercept(m) ? vcat(m.c, m.phi, m.theta) : vcat(m.phi, m.theta)
StatsAPI.coef(m::SARIMAModel) = _has_intercept(m) ? vcat(m.c, m.phi, m.theta, m.Phi, m.Theta) : vcat(m.phi, m.theta, m.Phi, m.Theta)

# Residuals
StatsAPI.residuals(m::AbstractARIMAModel) = m.residuals

# Fitted values
StatsAPI.predict(m::AbstractARIMAModel) = m.fitted
StatsAPI.fitted(m::AbstractARIMAModel) = m.fitted

# Log-likelihood and information criteria
StatsAPI.loglikelihood(m::AbstractARIMAModel) = m.loglik
StatsAPI.aic(m::AbstractARIMAModel) = m.aic
StatsAPI.bic(m::AbstractARIMAModel) = m.bic

# Degrees of freedom (includes σ² and intercept only when estimated)
StatsAPI.dof(m::AbstractARIMAModel) = ar_order(m) + ma_order(m) + (_has_intercept(m) ? 2 : 1)
StatsAPI.dof(m::SARIMAModel) = m.p + m.q + m.P + m.Q + (_has_intercept(m) ? 2 : 1)

# Number of leading burn-in/conditioning slots excluded from CSS likelihood & variance
function _arima_css_offset(m::AbstractARIMAModel)
    m.method === :css || return 0
    m isa SARIMAModel && return max(length(m.phi_expanded), length(m.theta_expanded))
    return max(ar_order(m), ma_order(m))
end

# Residual degrees of freedom (aligned with effective post-conditioning residuals)
function StatsAPI.dof_residual(m::AbstractARIMAModel)
    n_eff = max(length(m.residuals) - _arima_css_offset(m), 0)
    return n_eff - dof(m) + 1
end

# R-squared (proportion of variance explained on the modeled working series)
function StatsAPI.r2(m::AbstractARIMAModel)
    y_target = (m isa ARIMAModel || m isa SARIMAModel) ? m.y_diff : m.y
    off = _arima_css_offset(m)
    res_eff = off > 0 && off < length(m.residuals) ? @view(m.residuals[(off + 1):end]) : m.residuals
    y_eff = @view y_target[(end - length(res_eff) + 1):end]
    y_centered = y_eff .- mean(y_eff)
    ss_tot = sum(abs2, y_centered)
    ss_res = sum(abs2, res_eff)
    ss_tot <= zero(eltype(m.residuals)) && return zero(eltype(m.residuals))
    max(1 - ss_res / ss_tot, zero(eltype(m.residuals)))
end

# Abstract fallback throws per ADR-02 (all concrete ARIMA subtypes implement full joint vcov)
function StatsAPI.vcov(m::AbstractARIMAModel)
    throw(ArgumentError(
        "StatsAPI.vcov is not implemented for $(typeof(m)): no joint covariance estimator is available."))
end

# Confidence intervals
function StatsAPI.confint(m::AbstractARIMAModel; level::Real=DEFAULT_CI_MACRO)
    lv = _validate_conf_level(level)
    T = eltype(m.y)
    se = stderror(m)
    z = T(_conf_z(lv))
    c = coef(m)
    hcat(c .- z .* se, c .+ z .* se)
end

# Model is linear
StatsAPI.islinear(::AbstractARIMAModel) = true

# =============================================================================
# Display Methods
# =============================================================================

function _show_arima_model(io::IO, header::String, m::AbstractARIMAModel;
                           phi::Vector=Float64[], theta::Vector=Float64[],
                           Phi::Vector=Float64[], Theta::Vector=Float64[])
    # Build parameter names and values
    has_int = _has_intercept(m)
    param_names = has_int ? String[_INTERCEPT_LABEL] : String[]
    param_vals = has_int ? eltype(m.y)[m.c] : eltype(m.y)[]
    for (i, p) in enumerate(phi)
        push!(param_names, "φ[$i]")
        push!(param_vals, p)
    end
    for (i, t) in enumerate(theta)
        push!(param_names, "θ[$i]")
        push!(param_vals, t)
    end
    for (i, v) in enumerate(Phi)
        push!(param_names, "Φ[$i]")
        push!(param_vals, v)
    end
    for (i, v) in enumerate(Theta)
        push!(param_names, "Θ[$i]")
        push!(param_vals, v)
    end

    # Compute standard errors
    T_float = eltype(m.y)
    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T_float(NaN), length(param_vals))
    end
    # Pad SE if shorter (shouldn't happen, but defensive)
    while length(se) < length(param_vals)
        push!(se, T_float(NaN))
    end

    # Two-column specification header (aligned with effective post-conditioning residuals)
    T_obs = length(m.y)
    n_eff = max(length(m.residuals) - _arima_css_offset(m), 0)
    offset = max(T_obs - n_eff, 0)
    sample_span = if m.dates !== nothing && length(m.dates) >= T_obs && T_obs > offset
        "$(m.dates[offset + 1]) – $(m.dates[T_obs])"
    else
        T_obs > offset ? "$(offset + 1) – $(T_obs)" : "—"
    end
    r2_val = r2(m)
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    left_spec = Pair[
        "Sample (adjusted)"     => sample_span,
        "Included observations" => n_eff,
        "Method"                => _label(m.method),
        "S.E. of regression"    => _fmt(sqrt(m.sigma2)),
        "Converged"             => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
        "R²"             => _fmt(r2_val),
        "σ²"             => _fmt(m.sigma2),
    ]
    _estimation_header(io, header, left_spec, right_spec; banner_warning=banner)

    # Publication-quality coefficient table
    if !isempty(param_vals)
        lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
        _coef_table(io, "Parameter Estimates", param_names, param_vals, se;
                    dist=:z, level=lv)
        _sig_legend(io)
    end
end

Base.show(io::IO, m::ARModel) = _show_arima_model(io, "AR($(m.p)) Model", m; phi=m.phi)
Base.show(io::IO, m::MAModel) = _show_arima_model(io, "MA($(m.q)) Model", m; theta=m.theta)
Base.show(io::IO, m::ARMAModel) = _show_arima_model(io, "ARMA($(m.p),$(m.q)) Model", m; phi=m.phi, theta=m.theta)
Base.show(io::IO, m::ARIMAModel) = _show_arima_model(io, "ARIMA($(m.p),$(m.d),$(m.q)) Model", m; phi=m.phi, theta=m.theta)
Base.show(io::IO, m::SARIMAModel) = _show_arima_model(
    io, "SARIMA($(m.p),$(m.d),$(m.q))($(m.P),$(m.D),$(m.Q))[$(m.s)] Model", m;
    phi=m.phi, theta=m.theta, Phi=m.Phi, Theta=m.Theta)

function Base.show(io::IO, f::ARIMAForecast)
    h = f.horizon
    n_show = min(10, h)
    ci_pct = _ci_pct(f.conf_level)
    _forecast_horizon_table(io, "ARIMA Forecast (h=$h, $(ci_pct)% CI)",
                            1:n_show, @view(f.forecast[1:n_show]);
                            se = @view(f.se[1:n_show]),
                            lower = @view(f.ci_lower[1:n_show]),
                            upper = @view(f.ci_upper[1:n_show]),
                            conf_level = f.conf_level,
                            digits = 4)
    if h > n_show
        _show_note(io, "... ($(h - n_show) more horizons)")
    end
end

function Base.show(io::IO, r::ARIMAOrderSelection)
    aic_val = _fmt(r.aic_matrix[r.best_p_aic+1, r.best_q_aic+1]; digits=2)
    bic_val = _fmt(r.bic_matrix[r.best_p_bic+1, r.best_q_bic+1]; digits=2)
    aicc_idx = argmin(r.aicc_matrix)
    best_p_aicc, best_q_aicc = aicc_idx[1] - 1, aicc_idx[2] - 1
    aicc_val = _fmt(r.aicc_matrix[aicc_idx]; digits=2)
    data = Any[
        "AIC"  r.best_p_aic  r.best_q_aic  aic_val;
        "AICc" best_p_aicc   best_q_aicc   aicc_val;
        "BIC"  r.best_p_bic  r.best_q_bic  bic_val
    ]
    _pretty_table(io, data;
        title = "ARIMA Order Selection (criterion=$(uppercase(string(r.criterion))))",
        column_labels = ["Criterion", "p", "q", "Value"],
        alignment = [:l, :r, :r, :r],
    )
    mat = r.criterion === :aic ? r.aic_matrix : (r.criterion === :aicc ? r.aicc_matrix : r.bic_matrix)
    crit_lbl = uppercase(string(r.criterion))
    P, Q = size(mat)
    grid = Matrix{Any}(undef, P, Q + 1)
    for p in 1:P
        grid[p, 1] = "p=$(p-1)"
        for q in 1:Q
            v = _fmt(mat[p, q]; digits=2)
            grid[p, q+1] = (p - 1 == r.best_p && q - 1 == r.best_q) ? "[$v]" : v
        end
    end
    _pretty_table(io, grid;
        title = "$crit_lbl grid (ARMA p×q; [·] = selected)",
        column_labels = vcat([""], ["q=$(q-1)" for q in 1:Q]),
        alignment = vcat([:l], fill(:r, Q)))
end

# =============================================================================
# ARFIMA Model (EV-13) — fractional integration
# =============================================================================

"""
    ARFIMAModel{T} <: AbstractARIMAModel

Autoregressive fractionally integrated moving average ARFIMA(p,d,q) model with a
fractional integration order `d ∈ (−0.5, 0.5)`:

    φ(L) (1−L)^d (yₜ − μ) = θ(L) εₜ

# Fields
- `y::Vector{T}`: Original data
- `p::Int`: AR order
- `d::T`: Fractional integration order
- `q::Int`: MA order
- `c::T`: Process mean μ (centered before fractional differencing in both `:css` and `:mle`)
- `phi::Vector{T}`: AR coefficients [φ₁, …, φₚ]
- `theta::Vector{T}`: MA coefficients [θ₁, …, θq]
- `sigma2::T`: Innovation variance
- `d_se::T`: Standard error of `d` (logit delta method)
- `residuals::Vector{T}`: One-step innovations
- `fitted::Vector{T}`: One-step predictions
- `loglik::T`: Log-likelihood (exact for `:mle`, conditional for `:css`)
- `aic::T`, `bic::T`: Information criteria
- `method::Symbol`: Estimation method (`:css` or `:mle`)
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `y` (`nothing` when not supplied)
- `trunc_lag::Int`: ψ-weight truncation lag used for exact-ML autocovariances (default `200`)
"""
struct ARFIMAModel{T<:AbstractFloat} <: AbstractARIMAModel{T}
    y::Vector{T}
    p::Int
    d::T
    q::Int
    c::T
    phi::Vector{T}
    theta::Vector{T}
    sigma2::T
    d_se::T
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
    trunc_lag::Int
end

ARFIMAModel(y::Vector{T}, p::Int, d::T, q::Int, c::T, phi::Vector{T},
            theta::Vector{T}, sigma2::T, d_se::T, residuals::Vector{T},
            fitted::Vector{T}, loglik::T, aic::T, bic::T, method::Symbol,
            converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    ARFIMAModel{T}(y, p, d, q, c, phi, theta, sigma2, d_se, residuals,
                   fitted, loglik, aic, bic, method, converged, iterations, nothing, 200)

ARFIMAModel{T}(y, p, d, q, c, phi, theta, sigma2, d_se, residuals,
               fitted, loglik, aic, bic, method, converged, iterations) where {T<:AbstractFloat} =
    ARFIMAModel{T}(y, p, d, q, c, phi, theta, sigma2, d_se, residuals,
                   fitted, loglik, aic, bic, method, converged, iterations, nothing, 200)

ARFIMAModel(y::Vector{T}, p::Int, d::T, q::Int, c::T, phi::Vector{T},
            theta::Vector{T}, sigma2::T, d_se::T, residuals::Vector{T},
            fitted::Vector{T}, loglik::T, aic::T, bic::T, method::Symbol,
            converged::Bool, iterations::Int,
            dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    ARFIMAModel{T}(y, p, d, q, c, phi, theta, sigma2, d_se, residuals,
                   fitted, loglik, aic, bic, method, converged, iterations, dates, 200)

ARFIMAModel{T}(y, p, d, q, c, phi, theta, sigma2, d_se, residuals,
               fitted, loglik, aic, bic, method, converged, iterations,
               dates) where {T<:AbstractFloat} =
    ARFIMAModel{T}(y, p, d, q, c, phi, theta, sigma2, d_se, residuals,
                   fitted, loglik, aic, bic, method, converged, iterations, dates, 200)

ar_order(m::ARFIMAModel) = m.p
ma_order(m::ARFIMAModel) = m.q
diff_order(m::ARFIMAModel) = m.d

# coef ordering: [c, d, φ…, θ…]
StatsAPI.coef(m::ARFIMAModel) = vcat(m.c, m.d, m.phi, m.theta)
StatsAPI.dof(m::ARFIMAModel) = m.p + m.q + 3   # c/μ, d, σ² + φ + θ

function Base.show(io::IO, m::ARFIMAModel)
    T = eltype(m.y)
    param_names = String[_INTERCEPT_LABEL, "d"]
    param_vals = T[m.c, m.d]
    for (i, ph) in enumerate(m.phi)
        push!(param_names, "φ[$i]"); push!(param_vals, ph)
    end
    for (j, th) in enumerate(m.theta)
        push!(param_names, "θ[$j]"); push!(param_vals, th)
    end
    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), length(param_vals))
    end
    while length(se) < length(param_vals)
        push!(se, T(NaN))
    end
    header = "ARFIMA($(m.p),$(_fmt(m.d; digits=4)),$(m.q)) Model"
    T_obs = length(m.y)
    n_eff = max(length(m.residuals) - _arima_css_offset(m), 0)
    offset = max(T_obs - n_eff, 0)
    sample_span = if m.dates !== nothing && length(m.dates) >= T_obs && T_obs > offset
        "$(m.dates[offset + 1]) – $(m.dates[T_obs])"
    else
        T_obs > offset ? "$(offset + 1) – $(T_obs)" : "—"
    end
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    left_spec = Pair[
        "Sample (adjusted)"     => sample_span,
        "Included observations" => n_eff,
        "d (frac. integ.)"      => _fmt(m.d; digits=4),
        "Method"                => _label(m.method),
        "S.E. of regression"    => _fmt(sqrt(m.sigma2)),
        "Converged"             => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
        "σ²"             => _fmt(m.sigma2),
    ]
    _estimation_header(io, header, left_spec, right_spec; banner_warning=banner)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Parameter Estimates", param_names, param_vals, se;
                dist=:z, level=lv)
    _sig_legend(io)
end

# =============================================================================
# Semiparametric d-estimator results (GPH, local Whittle)
# =============================================================================

"""
    GPHResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Geweke & Porter-Hudak (1983) log-periodogram estimate and hypothesis test of the
fractional integration order `d` under ``H_0: d = 0``.

# Fields
- `d::T`: Estimated fractional integration order.
- `se::T`: Asymptotic standard error of `d`.
- `tstat::T`: Two-sided normal z-statistic for ``H_0: d = 0``.
- `pval::T`: Two-sided p-value for ``H_0: d = 0``.
- `m::Int`: Number of Fourier frequencies used in the log-periodogram regression.
- `n::Int`: Length of the input series.
- `trim::Int`: Number of lowest Fourier frequencies trimmed.

# See Also
[`test_gph`](@ref), [`LocalWhittleResult`](@ref)
"""
struct GPHResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    d::T
    se::T
    tstat::T
    pval::T
    m::Int
    n::Int
    trim::Int
end

StatsAPI.nobs(r::GPHResult) = r.n
StatsAPI.pvalue(r::GPHResult) = r.pval

"""
    LocalWhittleResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest

Robinson (1995) semiparametric local Whittle estimate and hypothesis test of the
fractional integration order `d` under ``H_0: d = 0``.

# Fields
- `d::T`: Estimated fractional integration order.
- `se::T`: Asymptotic standard error ``1 / (2\\sqrt{m})``.
- `tstat::T`: Two-sided normal z-statistic for ``H_0: d = 0``.
- `pval::T`: Two-sided p-value for ``H_0: d = 0``.
- `m::Int`: Number of Fourier frequencies used in the local Whittle objective.
- `n::Int`: Length of the input series.
- `objective::T`: Minimized local Whittle objective value ``R(\\hat{d})``.

# See Also
[`test_local_whittle`](@ref), [`GPHResult`](@ref)
"""
struct LocalWhittleResult{T<:AbstractFloat} <: StatsAPI.HypothesisTest
    d::T
    se::T
    tstat::T
    pval::T
    m::Int
    n::Int
    objective::T
end

StatsAPI.nobs(r::LocalWhittleResult) = r.n
StatsAPI.pvalue(r::LocalWhittleResult) = r.pval

function Base.show(io::IO, r::GPHResult)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(r)))
    _coef_table(io, "GPH Log-Periodogram Regression (Geweke–Porter-Hudak 1983)",
                ["d"], [r.d], [r.se]; dist=:z, level=lv)
    _pretty_table(io, Any[
        "Frequencies (m)" r.m;
        "Trimmed"         r.trim;
        "Observations"    r.n;
        "H₀"              "d = 0"
    ]; column_labels=["", "Value"], alignment=[:l, :r])
    _sig_legend(io)
end

function Base.show(io::IO, r::LocalWhittleResult)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(r)))
    _coef_table(io, "Local Whittle Estimator (Robinson 1995)",
                ["d"], [r.d], [r.se]; dist=:z, level=lv)
    _pretty_table(io, Any[
        "Frequencies (m)" r.m;
        "Observations"    r.n;
        "R(d̂)"            _fmt(r.objective);
        "H₀"              "d = 0"
    ]; column_labels=["", "Value"], alignment=[:l, :r])
    _sig_legend(io)
end

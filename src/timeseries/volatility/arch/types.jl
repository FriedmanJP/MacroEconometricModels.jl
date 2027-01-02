# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions and StatsAPI interface for ARCH models.
"""

# =============================================================================
# ARCH Model Type
# =============================================================================

"""
    ARCHModel{T} <: AbstractVolatilityModel

ARCH(q) model (Engle 1982): εₜ = σₜ zₜ, σ²ₜ = ω + α₁ε²ₜ₋₁ + ... + αqε²ₜ₋q

# Fields
- `y::Vector{T}`: Original data
- `q::Int`: ARCH order
- `mu::T`: Mean (intercept)
- `omega::T`: Variance intercept (ω > 0)
- `alpha::Vector{T}`: ARCH coefficients [α₁, ..., αq]
- `conditional_variance::Vector{T}`: Estimated conditional variances σ²ₜ
- `standardized_residuals::Vector{T}`: Standardized residuals zₜ = εₜ/σₜ
- `residuals::Vector{T}`: Raw residuals εₜ = yₜ - μ
- `fitted::Vector{T}`: Fitted values (mean)
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of iterations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct ARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    q::Int
    mu::T
    omega::T
    alpha::Vector{T}
    conditional_variance::Vector{T}
    standardized_residuals::Vector{T}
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

ARCHModel{T}(y, q, mu, omega, alpha, conditional_variance, standardized_residuals,
             residuals, fitted, loglik, aic, bic, method, converged, iterations) where {T<:AbstractFloat} =
    ARCHModel{T}(y, q, mu, omega, alpha, conditional_variance, standardized_residuals,
                 residuals, fitted, loglik, aic, bic, method, converged, iterations, nothing)
ARCHModel(y::Vector{T}, q::Int, mu::T, omega::T, alpha::Vector{T},
          conditional_variance::Vector{T}, standardized_residuals::Vector{T},
          residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
          method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat} =
    ARCHModel{T}(y, q, mu, omega, alpha, conditional_variance, standardized_residuals,
                 residuals, fitted, loglik, aic, bic, method, converged, iterations, nothing)

# =============================================================================
# Volatility Forecast Result (shared across all volatility models)
# =============================================================================

"""
    VolatilityForecast{T}

Forecast result from a volatility model.

# Fields
- `forecast::Vector{T}`: Point forecasts of conditional variance
- `ci_lower::Vector{T}`: Lower confidence interval bound
- `ci_upper::Vector{T}`: Upper confidence interval bound
- `se::Vector{T}`: Standard errors of forecasts
- `horizon::Int`: Forecast horizon
- `conf_level::T`: Confidence level (e.g., 0.95)
- `model_type::Symbol`: Source model type (:arch, :garch, :egarch, :gjr_garch, :sv)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct VolatilityForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Vector{T}
    ci_lower::Vector{T}
    ci_upper::Vector{T}
    se::Vector{T}
    horizon::Int
    conf_level::T
    model_type::Symbol
    dates::Union{Nothing,Vector{String}}
end

VolatilityForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, model_type) where {T<:AbstractFloat} =
    VolatilityForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, model_type, nothing)
VolatilityForecast(forecast::Vector{T}, ci_lower::Vector{T}, ci_upper::Vector{T},
                   se::Vector{T}, horizon::Int, conf_level::T, model_type::Symbol) where {T<:AbstractFloat} =
    VolatilityForecast{T}(forecast, ci_lower, ci_upper, se, horizon, conf_level, model_type, nothing)

# =============================================================================
# Type Accessors
# =============================================================================

"""
    arch_order(m::AbstractVolatilityModel) -> Int

Return the ARCH order `q` (number of lagged squared-residual terms) of a
fitted volatility model.

# Arguments
- `m::AbstractVolatilityModel`: Fitted ARCH or GARCH-family volatility model.

# Returns
- `Int`: ARCH lag order `q`.

# See Also
[`garch_order`](@ref), [`persistence`](@ref)
"""
arch_order(m::ARCHModel) = m.q

"""Return persistence Σαᵢ for ARCH model."""
persistence(m::ARCHModel) = sum(m.alpha)

"""
    halflife(m::AbstractVolatilityModel) -> AbstractFloat

Compute the half-life of volatility shocks ``\\log(0.5) / \\log(\\text{persistence})``
for a fitted volatility model. Returns `Inf` when persistence is non-positive or `≥ 1`.

# Arguments
- `m::AbstractVolatilityModel`: Fitted ARCH or GARCH-family volatility model.

# Returns
- `AbstractFloat`: Number of periods for a volatility shock to decay by half (`Inf` if non-stationary or zero persistence).

# See Also
[`persistence`](@ref), [`unconditional_variance`](@ref)
"""
function halflife(m::ARCHModel)
    p = persistence(m)
    p <= zero(p) && return Inf
    p >= one(p) && return Inf
    log(typeof(p)(0.5)) / log(p)
end

"""
    unconditional_variance(m::AbstractVolatilityModel) -> AbstractFloat

Compute the long-run (unconditional) variance of a fitted volatility model
(e.g., ``\\omega / (1 - \\sum \\alpha_i)`` for ARCH, ``\\omega / (1 - \\sum \\alpha_i - \\sum \\beta_j)``
for GARCH). Returns `Inf` when persistence is `≥ 1`.

# Arguments
- `m::AbstractVolatilityModel`: Fitted ARCH or GARCH-family volatility model.

# Returns
- `AbstractFloat`: Unconditional variance (`Inf` when variance-nonstationary).

# See Also
[`persistence`](@ref), [`halflife`](@ref)
"""
function unconditional_variance(m::ARCHModel)
    p = persistence(m)
    p >= one(p) && return typeof(m.omega)(Inf)
    m.omega / (one(p) - p)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

"""Number of observations."""
StatsAPI.nobs(m::ARCHModel) = length(m.y)

"""Coefficient vector `[μ, ω, α₁, …, αq]`."""
StatsAPI.coef(m::ARCHModel) = vcat(m.mu, m.omega, m.alpha)

"""Raw residuals ``\\hat{\\varepsilon}_t``."""
StatsAPI.residuals(m::ARCHModel) = m.residuals

"""Conditional variance series ``\\hat{\\sigma}^2_t``."""
StatsAPI.predict(m::ARCHModel) = m.conditional_variance

"""Maximized log-likelihood."""
StatsAPI.loglikelihood(m::ARCHModel) = m.loglik

"""Akaike Information Criterion."""
StatsAPI.aic(m::ARCHModel) = m.aic

"""Bayesian Information Criterion."""
StatsAPI.bic(m::ARCHModel) = m.bic

"""Number of estimated parameters: `2 + q` (μ + ω + q alphas)."""
StatsAPI.dof(m::ARCHModel) = 2 + m.q  # mu + omega + q alphas

"""`false` — ARCH models are nonlinear."""
StatsAPI.islinear(::ARCHModel) = false

"""Residual degrees of freedom."""
StatsAPI.dof_residual(m::ARCHModel) = length(m.residuals) - dof(m)

# =============================================================================
# Shared StatsAPI methods for all volatility models
# =============================================================================

"""Abstract fallback throws per ADR-02 (all concrete volatility subtypes implement full joint vcov)."""
function StatsAPI.vcov(m::AbstractVolatilityModel)
    throw(ArgumentError(
        "StatsAPI.vcov is not implemented for $(typeof(m)): no joint covariance estimator is available."))
end

"""Confidence intervals for volatility model parameters."""
function StatsAPI.confint(m::AbstractVolatilityModel; level::Real=DEFAULT_CI_MACRO)
    lv = _validate_conf_level(level)
    T = eltype(m.y)
    se = stderror(m)
    z = T(_conf_z(lv))
    c = coef(m)
    hcat(c .- z .* se, c .+ z .* se)
end

# =============================================================================
# Display
# =============================================================================

function _show_volatility_model(io::IO, header::String, m;
                                 alpha::Vector=Float64[],
                                 beta::Vector=Float64[],
                                 gamma::Vector=Float64[])
    # Build parameter names and values
    T_float = eltype(m.y)
    param_names = String["μ (mean)", "ω (intercept)"]
    param_vals = T_float[m.mu, m.omega]
    for (i, a) in enumerate(alpha)
        push!(param_names, "α[$i]")
        push!(param_vals, a)
    end
    for (i, g) in enumerate(gamma)
        push!(param_names, "γ[$i]")
        push!(param_vals, g)
    end
    for (i, b) in enumerate(beta)
        push!(param_names, "β[$i]")
        push!(param_vals, b)
    end

    # Compute standard errors
    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T_float(NaN), length(param_vals))
    end
    while length(se) < length(param_vals)
        push!(se, T_float(NaN))
    end

    n_obs = length(m.y)
    pers = persistence(m)
    uv = unconditional_variance(m)
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    left_spec = Pair[
        "Sample"           => "1 – $(n_obs)",
        "Observations"     => n_obs,
        "Persistence"      => _fmt(pers),
        "Unconditional σ²" => (isfinite(uv) ? _fmt(uv) : "∞"),
        "Converged"        => _yesno(m.converged),
    ]
    if hasproperty(m, :dist) && m.dist !== :normal
        push!(left_spec, "Distribution" => _label(m.dist))
        if hasproperty(m, :shape) && isfinite(m.shape)
            push!(left_spec, "Shape (ν)" => _fmt(m.shape))
        end
    end
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, header, left_spec, right_spec; banner_warning=banner)

    # Publication-quality coefficient table
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Parameter Estimates", param_names, param_vals, se;
                dist=:z, level=lv)

    _sig_legend(io)
end

Base.show(io::IO, m::ARCHModel) = _show_volatility_model(io, "ARCH($(m.q)) Model", m; alpha=m.alpha)

function Base.show(io::IO, f::VolatilityForecast)
    h = f.horizon
    n_show = min(10, h)
    ci_pct = _ci_pct(f.conf_level)
    _forecast_horizon_table(io, "Volatility Forecast ($(f.model_type), h=$h, $(ci_pct)% CI)",
                            1:n_show, @view(f.forecast[1:n_show]);
                            se = @view(f.se[1:n_show]),
                            lower = @view(f.ci_lower[1:n_show]),
                            upper = @view(f.ci_upper[1:n_show]),
                            conf_level = f.conf_level,
                            point_label = "σ² Forecast",
                            digits = 4)
    if h > n_show
        _show_note(io, "... ($(h - n_show) more horizons)")
    end
    _show_note(io, "CI bounds are empirical quantiles of the simulated σ² paths " *
                   "(asymmetric); Std. Err. is the path std. dev., not a symmetric ±z·SE band.")
end

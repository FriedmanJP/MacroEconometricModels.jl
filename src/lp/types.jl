# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for Local Projection methods.

Implements types for:
- Core LP estimation (Jordà 2005)
- LP with IV (Stock & Watson 2018)
- Smooth LP with B-splines (Barnichon & Brownlees 2019)
- State-dependent LP (Auerbach & Gorodnichenko 2013)
- Propensity score LP (Angrist et al. 2018)

Note: GMM types are defined in gmm.jl
Note: Covariance estimator types are defined in covariance_estimators.jl
"""

using LinearAlgebra, StatsAPI

# =============================================================================
# Abstract Types
# =============================================================================

"""Abstract supertype for Local Projection models."""
abstract type AbstractLPModel <: StatsAPI.RegressionModel end

"""Abstract supertype for LP impulse response results."""
abstract type AbstractLPImpulseResponse <: AbstractImpulseResponse end

# Note: AbstractCovarianceEstimator and its subtypes (NeweyWestEstimator, WhiteEstimator,
# DriscollKraayEstimator) are now defined in covariance_estimators.jl

# =============================================================================
# Core LP Model Type (Jordà 2005)
# =============================================================================

"""
    LPModel{T} <: AbstractLPModel

Local Projection model estimated via OLS with robust standard errors (Jordà 2005).

The LP regression for horizon h:
    y_{t+h} = α_h + β_h * shock_t + Γ_h * controls_t + ε_{t+h}

Fields:
- Y: Response data matrix (T_obs × n_vars)
- shock_var: Index of shock variable in Y
- response_vars: Indices of response variables (default: all)
- horizon: Maximum IRF horizon H
- lags: Number of control lags included
- B: Vector of coefficient matrices, one per horizon h=0,...,H
- residuals: Vector of residual matrices per horizon
- vcov: Vector of robust covariance matrices per horizon
- T_eff: Effective sample sizes per horizon
- cov_estimator: Covariance estimator used
"""
struct LPModel{T<:AbstractFloat} <: AbstractLPModel
    Y::Matrix{T}
    shock_var::Int
    response_vars::Vector{Int}
    horizon::Int
    lags::Int
    B::Vector{Matrix{T}}
    residuals::Vector{Matrix{T}}
    vcov::Vector{Matrix{T}}
    T_eff::Vector{Int}
    cov_estimator::AbstractCovarianceEstimator
    varnames::Vector{String}

    function LPModel(Y::Matrix{T}, shock_var::Int, response_vars::Vector{Int},
                     horizon::Int, lags::Int, B::Vector{Matrix{T}},
                     residuals::Vector{Matrix{T}}, vcov::Vector{Matrix{T}},
                     T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                     varnames::Vector{String}=["y$i" for i in 1:size(Y,2)]) where {T<:AbstractFloat}
        n = size(Y, 2)
        1 <= shock_var <= n || throw(ArgumentError(
            "LPModel: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
        all(1 .<= response_vars .<= n) || throw(ArgumentError(
            "LPModel: response_vars=$response_vars contains indices outside 1:$n — pass indices within 1:$n."))
        horizon >= 0 || throw(ArgumentError(
            "LPModel: horizon must be non-negative, got horizon=$horizon — set horizon ≥ 0."))
        lags >= 0 || throw(ArgumentError(
            "LPModel: lags must be non-negative, got lags=$lags — set lags ≥ 0."))
        length(B) == horizon + 1 || throw(DimensionMismatch(
            "LPModel: length(B)=$(length(B)) does not match horizon + 1 = $(horizon + 1) — supply one coefficient matrix per horizon 0:$horizon."))
        length(residuals) == horizon + 1 || throw(DimensionMismatch(
            "LPModel: length(residuals)=$(length(residuals)) does not match horizon + 1 = $(horizon + 1) — supply one residual matrix per horizon 0:$horizon."))
        length(vcov) == horizon + 1 || throw(DimensionMismatch(
            "LPModel: length(vcov)=$(length(vcov)) does not match horizon + 1 = $(horizon + 1) — supply one covariance matrix per horizon 0:$horizon."))
        length(T_eff) == horizon + 1 || throw(DimensionMismatch(
            "LPModel: length(T_eff)=$(length(T_eff)) does not match horizon + 1 = $(horizon + 1) — supply one effective sample size per horizon 0:$horizon."))
        new{T}(Y, shock_var, response_vars, horizon, lags, B, residuals, vcov, T_eff, cov_estimator, varnames)
    end
end

# Convenience constructor with type promotion
function LPModel(Y::AbstractMatrix, shock_var::Int, response_vars::Vector{Int},
                 horizon::Int, lags::Int, B::Vector{<:AbstractMatrix},
                 residuals::Vector{<:AbstractMatrix}, vcov::Vector{<:AbstractMatrix},
                 T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                 varnames::Vector{String}=["y$i" for i in 1:size(Y,2)])
    T = promote_type(eltype(Y), eltype(first(B)))
    LPModel(Matrix{T}(Y), shock_var, response_vars, horizon, lags,
            [Matrix{T}(b) for b in B], [Matrix{T}(r) for r in residuals],
            [Matrix{T}(v) for v in vcov], T_eff, cov_estimator, varnames)
end

# Accessors
nvars(model::LPModel) = size(model.Y, 2)
nlags(model::LPModel) = model.lags
nhorizons(model::LPModel) = model.horizon + 1
nresponse(model::LPModel) = length(model.response_vars)

# =============================================================================
# LP Impulse Response Type
# =============================================================================

"""
    LPImpulseResponse{T} <: AbstractLPImpulseResponse

LP-based impulse response function with confidence intervals from robust standard errors.

Fields:
- values: Point estimates (H+1 × n_response)
- ci_lower: Lower CI bounds
- ci_upper: Upper CI bounds
- se: Standard errors
- horizon: Maximum horizon
- response_vars: Names of response variables
- shock_var: Name of shock variable
- cov_type: Covariance estimator type
- conf_level: Confidence level used
"""
struct LPImpulseResponse{T<:AbstractFloat} <: AbstractLPImpulseResponse
    values::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    se::Matrix{T}
    horizon::Int
    response_vars::Vector{String}
    shock_var::String
    cov_type::Symbol
    conf_level::T

    function LPImpulseResponse{T}(values::Matrix{T}, ci_lower::Matrix{T}, ci_upper::Matrix{T},
                                   se::Matrix{T}, horizon::Int, response_vars::Vector{String},
                                   shock_var::String, cov_type::Symbol, conf_level::T) where {T<:AbstractFloat}
        size(values) == size(ci_lower) == size(ci_upper) == size(se) || throw(DimensionMismatch(
            "LPImpulseResponse: values $(size(values)), ci_lower $(size(ci_lower)), ci_upper $(size(ci_upper)), and se $(size(se)) must have identical dimensions."))
        size(values, 1) == horizon + 1 || throw(DimensionMismatch(
            "LPImpulseResponse: values row count ($(size(values, 1))) must equal horizon + 1 = $(horizon + 1) — align rows with horizons 0:$horizon."))
        length(response_vars) == size(values, 2) || throw(DimensionMismatch(
            "LPImpulseResponse: length(response_vars)=$(length(response_vars)) must equal values column count ($(size(values, 2)))."))
        0 < conf_level < 1 || throw(ArgumentError(
            "LPImpulseResponse: conf_level must lie strictly in (0, 1), got conf_level=$conf_level — choose e.g. 0.68 or 0.90."))
        new{T}(values, ci_lower, ci_upper, se, horizon, response_vars, shock_var, cov_type, conf_level)
    end
end

# =============================================================================

# LP variant types (LP-IV, Smooth, State-Dependent, Propensity) — extracted to types_variants.jl
include("types_variants.jl")

# =============================================================================
# Structural LP Type (Plagborg-Møller & Wolf 2021)
# =============================================================================

"""
    StructuralLP{T} <: AbstractFrequentistResult

Structural Local Projection result combining VAR-based identification with LP estimation.

Estimates multi-shock IRFs by computing orthogonalized structural shocks from a VAR model
and using them as regressors in LP regressions (Plagborg-Møller & Wolf 2021).

Fields:
- `irf`: 3D impulse responses (H × n × n) — reuses `ImpulseResponse{T}`
- `structural_shocks`: Structural shocks (T_eff × n)
- `var_model`: Underlying VAR model used for identification
- `Q`: Rotation/identification matrix
- `method`: Identification method used (:cholesky, :sign, :long_run, :fastica, etc.)
- `lags`: Number of LP control lags
- `cov_type`: HAC estimator type
- `se`: Standard errors (H × n × n)
- `lp_models`: Individual LP model per shock
"""
struct StructuralLP{T<:AbstractFloat} <: AbstractFrequentistResult
    irf::ImpulseResponse{T}
    structural_shocks::Matrix{T}
    var_model::VARModel{T}
    Q::Matrix{T}
    method::Symbol
    lags::Int
    cov_type::Symbol
    se::Array{T,3}
    lp_models::Vector{LPModel{T}}
    # MC honesty counts (#244): block-bootstrap draws requested, usable, and dropped.
    # All zero unless the result was built with ci_type=:bootstrap.
    n_requested::Int
    n_effective::Int
    n_failed::Int
    manifest::Union{ReproManifest,Nothing}
end

StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models,
                n_requested, n_effective, n_failed; manifest=nothing) where {T} =
    StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models,
                    n_requested, n_effective, n_failed, manifest)

# Backward-compatible constructor (pre-#244, no bootstrap counts ⇒ all zero).
StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models) where {T} =
    StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models, 0, 0, 0)

# Accessors
nvars(slp::StructuralLP) = nvars(slp.var_model)

# =============================================================================
# LP Forecast Type
# =============================================================================

"""
    LPForecast{T}

Direct multi-step LP forecast result.

Each horizon h uses its own regression coefficients directly (no recursion),
producing ŷ_{T+h} = α_h + β_h·shock_h + Γ_h·controls_T.

Fields:
- `forecast`: Point forecasts (H × n_response)
- `ci_lower`: Lower CI bounds (H × n_response)
- `ci_upper`: Upper CI bounds (H × n_response)
- `se`: Standard errors (H × n_response)
- `horizon`: Maximum forecast horizon
- `response_vars`: Response variable indices
- `shock_var`: Shock variable index
- `shock_path`: Assumed shock trajectory
- `conf_level`: Confidence level
- `ci_method`: CI method (:analytical, :bootstrap, :none)
"""
struct LPForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    se::Matrix{T}
    horizon::Int
    response_vars::Vector{Int}
    shock_var::Int
    shock_path::Vector{T}
    conf_level::T
    ci_method::Symbol
    varnames::Vector{String}

    function LPForecast(forecast::Matrix{T}, ci_lower::Matrix{T}, ci_upper::Matrix{T},
                        se::Matrix{T}, horizon::Int, response_vars::Vector{Int},
                        shock_var::Int, shock_path::Vector{T}, conf_level::T,
                        ci_method::Symbol, varnames::Vector{String}=["y$i" for i in 1:max(maximum(response_vars), shock_var)]) where {T<:AbstractFloat}
        size(forecast) == size(ci_lower) == size(ci_upper) == size(se) || throw(DimensionMismatch(
            "LPForecast: forecast $(size(forecast)), ci_lower $(size(ci_lower)), ci_upper $(size(ci_upper)), and se $(size(se)) must have identical dimensions."))
        size(forecast, 1) == horizon || throw(DimensionMismatch(
            "LPForecast: forecast row count ($(size(forecast, 1))) must equal horizon=$horizon — align rows with horizons 1:$horizon."))
        size(forecast, 2) == length(response_vars) || throw(DimensionMismatch(
            "LPForecast: forecast column count ($(size(forecast, 2))) must equal length(response_vars)=$(length(response_vars))."))
        length(shock_path) == horizon || throw(DimensionMismatch(
            "LPForecast: shock_path length ($(length(shock_path))) must equal horizon=$horizon — supply a shock path of length $horizon."))
        0 < conf_level < 1 || throw(ArgumentError(
            "LPForecast: conf_level must lie strictly in (0, 1), got conf_level=$conf_level — choose e.g. 0.68 or 0.90."))
        ci_method ∈ (:analytical, :bootstrap, :none) || throw(ArgumentError(
            "LPForecast: unknown ci_method :$ci_method — choose :analytical, :bootstrap, or :none."))
        new{T}(forecast, ci_lower, ci_upper, se, horizon, response_vars,
               shock_var, shock_path, conf_level, ci_method, varnames)
    end
end

# =============================================================================
# LP-FEVD Type (Gorodnichenko & Lee 2019)
# =============================================================================

"""
    LPFEVD{T} <: AbstractFEVD

LP-based Forecast Error Variance Decomposition (Gorodnichenko & Lee 2019).

Uses R²-based estimator: regress estimated LP forecast errors on identified
structural shocks to measure the share of forecast error variance attributable
to each shock. Includes VAR-based bootstrap bias correction and CIs.

# Fields
- `proportions`: Raw FEVD estimates (n × n × H), `[i,j,h]` = share of
  variable i's h-step forecast error variance due to shock j
- `bias_corrected`: Bias-corrected FEVD (n × n × H)
- `se`: Bootstrap standard errors (n × n × H)
- `ci_lower`: Lower CI bounds (n × n × H)
- `ci_upper`: Upper CI bounds (n × n × H)
- `method`: Estimator (:r2, :lp_a, :lp_b)
- `horizon`: Maximum FEVD horizon
- `n_boot`: Number of bootstrap replications used
- `conf_level`: Confidence level for CIs
- `bias_correction`: Whether bias correction was applied

# Reference
Gorodnichenko, Y. & Lee, B. (2019). "Forecast Error Variance Decompositions
with Local Projections." *JBES*, 38(4), 921–933.
"""
struct LPFEVD{T<:AbstractFloat} <: AbstractFEVD
    proportions::Array{T,3}
    bias_corrected::Array{T,3}
    se::Array{T,3}
    ci_lower::Array{T,3}
    ci_upper::Array{T,3}
    method::Symbol
    horizon::Int
    n_boot::Int
    conf_level::T
    bias_correction::Bool
    variables::Vector{String}
    shocks::Vector{String}
    # Monte-Carlo honesty counts (#244): total bootstrap draws attempted across all
    # (shock, response) cells, how many were usable, and how many were dropped by the
    # recoverable-error catch in the bootstrap loop. n_requested==0 when n_boot==0.
    n_requested::Int
    n_effective::Int
    n_failed::Int
end

# Backward-compatible constructor (pre-#244 call sites without MC counts): assumes no
# dropped draws (n_effective == n_requested, n_failed == 0), n_requested == n_boot.
LPFEVD{T}(proportions, bias_corrected, se, ci_lower, ci_upper, method, horizon, n_boot,
          conf_level, bias_correction, variables, shocks) where {T} =
    LPFEVD{T}(proportions, bias_corrected, se, ci_lower, ci_upper, method, horizon, n_boot,
              conf_level, bias_correction, variables, shocks, n_boot, n_boot, 0)

# =============================================================================
# StatsAPI Interface for LP Models
# =============================================================================

StatsAPI.coef(model::LPModel) = model.B
StatsAPI.coef(model::LPModel, h::Int) = model.B[h + 1]
StatsAPI.residuals(model::LPModel) = model.residuals
StatsAPI.residuals(model::LPModel, h::Int) = model.residuals[h + 1]
StatsAPI.vcov(model::LPModel) = model.vcov
StatsAPI.vcov(model::LPModel, h::Int) = model.vcov[h + 1]
StatsAPI.nobs(model::LPModel) = size(model.Y, 1)
StatsAPI.nobs(model::LPModel, h::Int) = model.T_eff[h + 1]
StatsAPI.dof(model::LPModel) = sum(length(b) for b in model.B)
StatsAPI.islinear(::LPModel) = true

# For LPIVModel
StatsAPI.coef(model::LPIVModel) = model.B
StatsAPI.coef(model::LPIVModel, h::Int) = model.B[h + 1]
StatsAPI.residuals(model::LPIVModel) = model.residuals
StatsAPI.vcov(model::LPIVModel) = model.vcov
StatsAPI.nobs(model::LPIVModel) = size(model.Y, 1)
StatsAPI.islinear(::LPIVModel) = true

# For SmoothLPModel
StatsAPI.coef(model::SmoothLPModel) = model.theta
StatsAPI.residuals(model::SmoothLPModel) = model.residuals
StatsAPI.vcov(model::SmoothLPModel) = model.vcov_theta
StatsAPI.nobs(model::SmoothLPModel) = size(model.Y, 1)
StatsAPI.islinear(::SmoothLPModel) = true

# For StateLPModel
StatsAPI.residuals(model::StateLPModel) = model.residuals
StatsAPI.residuals(model::StateLPModel, h::Int) = model.residuals[h + 1]
StatsAPI.nobs(model::StateLPModel) = size(model.Y, 1)
StatsAPI.islinear(::StateLPModel) = true

# For PropensityLPModel
StatsAPI.coef(model::PropensityLPModel) = model.B
StatsAPI.residuals(model::PropensityLPModel) = model.residuals
StatsAPI.vcov(model::PropensityLPModel) = model.vcov
StatsAPI.nobs(model::PropensityLPModel) = size(model.Y, 1)
StatsAPI.islinear(::PropensityLPModel) = true


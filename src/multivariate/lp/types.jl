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


# =============================================================================
# Abstract Types
# =============================================================================

"""
    AbstractLPModel <: StatsAPI.RegressionModel

Abstract supertype for all Local Projection model estimators (standard LP, LP-IV,
smooth B-spline LP, state-dependent LP, and propensity-weighted LP).

# See Also
[`LPModel`](@ref), [`LPIVModel`](@ref), [`SmoothLPModel`](@ref), [`StateLPModel`](@ref), [`PropensityLPModel`](@ref)
"""
abstract type AbstractLPModel <: StatsAPI.RegressionModel end

"""
    AbstractLPImpulseResponse <: AbstractImpulseResponse

Abstract supertype for impulse response containers returned by Local Projection estimators.

# See Also
[`LPImpulseResponse`](@ref), [`AbstractLPModel`](@ref)
"""
abstract type AbstractLPImpulseResponse <: AbstractImpulseResponse end

# Note: AbstractCovarianceEstimator and its subtypes (NeweyWestEstimator, WhiteEstimator,
# DriscollKraayEstimator) are now defined in covariance_estimators.jl

# =============================================================================
# Core LP Model Type (Jordà 2005)
# =============================================================================

"""
    LPModel{T} <: AbstractLPModel

Local Projection model estimated via OLS with robust standard errors (Jordà 2005).

The LP regression for horizon ``h`` is
``y_{t+h} = \\alpha_h + \\beta_h \\cdot \\text{shock}_t + \\Gamma_h \\cdot \\text{controls}_t + \\varepsilon_{t+h}``.

# Fields
- `Y::Matrix{T}`: Response data matrix (`T_obs × n_vars`).
- `shock_var::Int`: Column index of the shock variable in `Y`.
- `response_vars::Vector{Int}`: Column indices of response variables.
- `horizon::Int`: Maximum IRF horizon `H`.
- `lags::Int`: Number of control lags included.
- `B::Vector{Matrix{T}}`: Coefficient matrices, one per horizon `h = 0, ..., H`.
- `residuals::Vector{Matrix{T}}`: Residual matrices per horizon.
- `vcov::Vector{Matrix{T}}`: Robust covariance matrices per horizon.
- `T_eff::Vector{Int}`: Effective sample sizes per horizon.
- `cov_estimator::AbstractCovarianceEstimator`: Robust covariance estimator used.
- `varnames::Vector{String}`: Variable names for columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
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
    dates::Union{Nothing,Vector{String}}

    function LPModel{T}(Y::Matrix{T}, shock_var::Int, response_vars::Vector{Int},
                        horizon::Int, lags::Int, B::Vector{Matrix{T}},
                        residuals::Vector{Matrix{T}}, vcov::Vector{Matrix{T}},
                        T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                        varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                        dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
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
        new{T}(Y, shock_var, response_vars, horizon, lags, B, residuals, vcov, T_eff, cov_estimator, varnames, dates)
    end
end

LPModel(Y::Matrix{T}, shock_var::Int, response_vars::Vector{Int},
        horizon::Int, lags::Int, B::Vector{Matrix{T}},
        residuals::Vector{Matrix{T}}, vcov::Vector{Matrix{T}},
        T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
        varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
        dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    LPModel{T}(Y, shock_var, response_vars, horizon, lags, B, residuals, vcov, T_eff, cov_estimator, varnames, dates)

# Convenience constructor with type promotion
function LPModel(Y::AbstractMatrix, shock_var::Int, response_vars::Vector{Int},
                 horizon::Int, lags::Int, B::Vector{<:AbstractMatrix},
                 residuals::Vector{<:AbstractMatrix}, vcov::Vector{<:AbstractMatrix},
                 T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                 varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                 dates::Union{Nothing,Vector{String}}=nothing)
    T = promote_type(eltype(Y), eltype(first(B)))
    LPModel{T}(Matrix{T}(Y), shock_var, response_vars, horizon, lags,
               [Matrix{T}(b) for b in B], [Matrix{T}(r) for r in residuals],
               [Matrix{T}(v) for v in vcov], T_eff, cov_estimator, varnames, dates)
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

# Fields
- `values::Matrix{T}`: Point estimates (`(H + 1) × n_response`).
- `ci_lower::Matrix{T}`: Lower confidence interval bounds (`(H + 1) × n_response`).
- `ci_upper::Matrix{T}`: Upper confidence interval bounds (`(H + 1) × n_response`).
- `se::Matrix{T}`: Standard errors (`(H + 1) × n_response`).
- `horizon::Int`: Maximum horizon `H`.
- `response_vars::Vector{String}`: Names of response variables.
- `shock_var::String`: Name of the shock variable.
- `cov_type::Symbol`: Covariance estimator type (`:newey_west`, `:white`, etc.).
- `conf_level::T`: Nominal confidence level used.
- `_cross_cov::Union{Nothing,Vector{Matrix{T}}}`: Optional per-response `(H+1) × (H+1)` cross-horizon covariance matrices used by [`cumulative_irf`](@ref).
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
    _cross_cov::Union{Nothing,Vector{Matrix{T}}}

    function LPImpulseResponse{T}(values::Matrix{T}, ci_lower::Matrix{T}, ci_upper::Matrix{T},
                                   se::Matrix{T}, horizon::Int, response_vars::Vector{String},
                                   shock_var::String, cov_type::Symbol, conf_level::T,
                                   _cross_cov::Union{Nothing,Vector{Matrix{T}}}=nothing) where {T<:AbstractFloat}
        size(values) == size(ci_lower) == size(ci_upper) == size(se) || throw(DimensionMismatch(
            "LPImpulseResponse: values $(size(values)), ci_lower $(size(ci_lower)), ci_upper $(size(ci_upper)), and se $(size(se)) must have identical dimensions."))
        size(values, 1) == horizon + 1 || throw(DimensionMismatch(
            "LPImpulseResponse: values row count ($(size(values, 1))) must equal horizon + 1 = $(horizon + 1) — align rows with horizons 0:$horizon."))
        length(response_vars) == size(values, 2) || throw(DimensionMismatch(
            "LPImpulseResponse: length(response_vars)=$(length(response_vars)) must equal values column count ($(size(values, 2)))."))
        0 < conf_level < 1 || throw(ArgumentError(
            "LPImpulseResponse: conf_level must lie strictly in (0, 1), got conf_level=$conf_level — choose e.g. 0.68 or 0.90."))
        if _cross_cov !== nothing
            length(_cross_cov) == size(values, 2) || throw(DimensionMismatch(
                "LPImpulseResponse: length(_cross_cov)=$(length(_cross_cov)) must equal values column count ($(size(values, 2)))."))
            for S in _cross_cov
                size(S) == (horizon + 1, horizon + 1) || throw(DimensionMismatch(
                    "LPImpulseResponse: each _cross_cov matrix must have size ($(horizon + 1), $(horizon + 1)), got $(size(S))."))
            end
        end
        new{T}(values, ci_lower, ci_upper, se, horizon, response_vars, shock_var, cov_type, conf_level, _cross_cov)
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

# Fields
- `irf::ImpulseResponse{T}`: 3D impulse responses (`(H + 1) × n × n`, covering `h = 0, ..., H` with index 1 as impact `B0`).
- `structural_shocks::Matrix{T}`: Identified structural shocks (`T_eff × n`).
- `var_model::VARModel{T}`: Underlying VAR model used for identification.
- `Q::Matrix{T}`: Rotation/identification matrix (`n × n`).
- `method::Symbol`: Identification method used (`:cholesky`, `:sign`, `:long_run`, `:fastica`, etc.).
- `lags::Int`: Number of LP control lags.
- `cov_type::Symbol`: HAC estimator type.
- `se::Array{T,3}`: Standard errors (`(H + 1) × n × n`, aligned with `irf.values`).
- `lp_models::Vector{LPModel{T}}`: Individual [`LPModel`](@ref) per structural shock.
- `n_requested::Int`: Number of bootstrap draws requested (`0` unless `ci_method=:bootstrap`).
- `n_effective::Int`: Number of usable bootstrap draws retained.
- `n_failed::Int`: Number of dropped bootstrap draws.
- `manifest::Union{ReproManifest,Nothing}=nothing`: Optional reproducibility manifest (also accepted as a keyword argument in the convenience constructor).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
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
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models,
                n_requested, n_effective, n_failed; dates=nothing, manifest=nothing) where {T} =
    StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models,
                    n_requested, n_effective, n_failed, dates, manifest)

StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models,
                n_requested, n_effective, n_failed, manifest::Union{ReproManifest,Nothing}) where {T} =
    StructuralLP{T}(irf, structural_shocks, var_model, Q, method, lags, cov_type, se, lp_models,
                    n_requested, n_effective, n_failed, nothing, manifest)

# Accessors
nvars(slp::StructuralLP) = nvars(slp.var_model)

# =============================================================================
# LP Forecast Type
# =============================================================================

"""
    LPForecast{T} <: AbstractForecastResult{T}

Direct multi-step LP forecast result.

Each horizon ``h`` projects the baseline response from the forecast-origin shock value ``s_T`` and predetermined controls, and adds
the causal shock-path convolution ``\\hat{y}_{T+h} = \\hat{\\alpha}_h + \\hat{\\beta}_h s_T + \\hat{\\Gamma}_h \\cdot \\text{controls}_T + \\sum_{m=0}^{h-1} \\hat{\\beta}_m \\cdot \\text{shock}_{h-m}``.

# Fields
- `forecast::Matrix{T}`: Point forecasts (`H × n_response`).
- `ci_lower::Matrix{T}`: Lower CI bounds (`H × n_response`).
- `ci_upper::Matrix{T}`: Upper CI bounds (`H × n_response`).
- `se::Matrix{T}`: Standard errors (`H × n_response`).
- `horizon::Int`: Maximum forecast horizon `H`.
- `response_vars::Vector{Int}`: Response variable column indices.
- `shock_var::Int`: Shock variable column index.
- `shock_path::Vector{T}`: Assumed shock trajectory of length `H`.
- `conf_level::T`: Nominal confidence level.
- `ci_method::Symbol`: Confidence interval method (`:analytical`, `:bootstrap`, or `:none`).
- `varnames::Vector{String}`: Variable names.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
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
    dates::Union{Nothing,Vector{String}}

    function LPForecast{T}(forecast::Matrix{T}, ci_lower::Matrix{T}, ci_upper::Matrix{T},
                           se::Matrix{T}, horizon::Int, response_vars::Vector{Int},
                           shock_var::Int, shock_path::Vector{T}, conf_level::T,
                           ci_method::Symbol,
                           varnames::Vector{String}=["y$i" for i in 1:max(maximum(response_vars), shock_var)],
                           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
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
               shock_var, shock_path, conf_level, ci_method, varnames, dates)
    end
end

LPForecast(forecast::Matrix{T}, ci_lower::Matrix{T}, ci_upper::Matrix{T},
           se::Matrix{T}, horizon::Int, response_vars::Vector{Int},
           shock_var::Int, shock_path::Vector{T}, conf_level::T,
           ci_method::Symbol,
           varnames::Vector{String}=["y$i" for i in 1:max(maximum(response_vars), shock_var)],
           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    LPForecast{T}(forecast, ci_lower, ci_upper, se, horizon, response_vars,
                  shock_var, shock_path, conf_level, ci_method, varnames, dates)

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
- `proportions::Array{T,3}`: Raw FEVD estimates (`n × n × H`), where `[i, j, h]` is the share of variable `i`'s `h`-step forecast error variance due to shock `j`.
- `bias_corrected::Array{T,3}`: Bias-corrected FEVD (`n × n × H`).
- `se::Array{T,3}`: Bootstrap standard errors (`n × n × H`).
- `ci_lower::Array{T,3}`: Lower CI bounds (`n × n × H`).
- `ci_upper::Array{T,3}`: Upper CI bounds (`n × n × H`).
- `method::Symbol`: Estimator (`:r2`, `:lp_a`, or `:lp_b`).
- `horizon::Int`: Maximum FEVD horizon.
- `n_boot::Int`: Number of bootstrap replications used.
- `conf_level::T`: Nominal confidence level for CIs.
- `bias_correction::Bool`: Whether VAR-based bootstrap bias correction was applied.
- `variables::Vector{String}`: Names of the response variables.
- `shocks::Vector{String}`: Names of the structural shocks.
- `n_requested::Int`: Total bootstrap draws attempted across all `(shock, response)` cells (`0` when `n_boot == 0`).
- `n_effective::Int`: Total usable bootstrap draws retained.
- `n_failed::Int`: Total bootstrap draws dropped due to numerical or estimation failures.

# References
- Gorodnichenko, Y. & Lee, B. (2019). Forecast Error Variance Decompositions
  with Local Projections. *Journal of Business & Economic Statistics*, 38(4), 921–933.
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


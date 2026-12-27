# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# LP-IV Model Type (Stock & Watson 2018)
# =============================================================================

"""
    LPIVModel{T} <: AbstractLPModel

Local Projection with Instrumental Variables (Stock & Watson 2018), estimated by 2SLS at each horizon.

# Fields
- `Y::Matrix{T}`: Response data matrix (`T_obs × n`).
- `shock_var::Int`: Column index of the endogenous shock variable.
- `response_vars::Vector{Int}`: Column indices of response variables.
- `instruments::Matrix{T}`: External instrument matrix (`T_obs × n_instruments`).
- `horizon::Int`: Maximum impulse response horizon.
- `lags::Int`: Number of control lags included.
- `B::Vector{Matrix{T}}`: 2SLS coefficient matrices per horizon.
- `residuals::Vector{Matrix{T}}`: Second-stage residuals per horizon.
- `vcov::Vector{Matrix{T}}`: Robust covariance matrices per horizon.
- `first_stage_F::Vector{T}`: First-stage F-statistics per horizon (for weak-IV diagnostics).
- `first_stage_coef::Vector{Vector{T}}`: First-stage instrument coefficient vectors per horizon.
- `T_eff::Vector{Int}`: Effective sample sizes per horizon.
- `cov_estimator::AbstractCovarianceEstimator`: Robust covariance estimator used.
- `varnames::Vector{String}`: Variable names for columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct LPIVModel{T<:AbstractFloat} <: AbstractLPModel
    Y::Matrix{T}
    shock_var::Int
    response_vars::Vector{Int}
    instruments::Matrix{T}
    horizon::Int
    lags::Int
    B::Vector{Matrix{T}}
    residuals::Vector{Matrix{T}}
    vcov::Vector{Matrix{T}}
    first_stage_F::Vector{T}
    first_stage_coef::Vector{Vector{T}}
    T_eff::Vector{Int}
    cov_estimator::AbstractCovarianceEstimator
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}

    function LPIVModel{T}(Y::Matrix{T}, shock_var::Int, response_vars::Vector{Int},
                          instruments::Matrix{T}, horizon::Int, lags::Int,
                          B::Vector{Matrix{T}}, residuals::Vector{Matrix{T}},
                          vcov::Vector{Matrix{T}}, first_stage_F::Vector{T},
                          first_stage_coef::Vector{Vector{T}}, T_eff::Vector{Int},
                          cov_estimator::AbstractCovarianceEstimator,
                          varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                          dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        n = size(Y, 2)
        1 <= shock_var <= n || throw(ArgumentError(
            "LPIVModel: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
        all(1 .<= response_vars .<= n) || throw(ArgumentError(
            "LPIVModel: response_vars=$response_vars contains indices outside 1:$n — pass indices within 1:$n."))
        size(instruments, 1) == size(Y, 1) || throw(DimensionMismatch(
            "LPIVModel: instruments row count ($(size(instruments, 1))) must equal Y row count ($(size(Y, 1))) — align instruments with Y."))
        size(instruments, 2) >= 1 || throw(IdentificationError(
            "LPIVModel: order condition fails with n_instruments=$(size(instruments, 2)) < 1 — supply at least 1 instrument column.";
            rank=size(instruments, 2), required_rank=1))
        length(first_stage_F) == horizon + 1 || throw(DimensionMismatch(
            "LPIVModel: length(first_stage_F)=$(length(first_stage_F)) does not match horizon + 1 = $(horizon + 1)."))
        new{T}(Y, shock_var, response_vars, instruments, horizon, lags, B, residuals,
               vcov, first_stage_F, first_stage_coef, T_eff, cov_estimator, varnames, dates)
    end
end

n_instruments(model::LPIVModel) = size(model.instruments, 2)

# =============================================================================
# B-Spline Basis Type
# =============================================================================

"""
    BSplineBasis{T}

Clamped B-spline basis for smooth local projections (Barnichon & Brownlees 2019).

# Fields
- `degree::Int`: Spline degree (typically `3` for cubic).
- `n_interior_knots::Int`: Number of interior knots.
- `knots::Vector{T}`: Full knot vector including clamped boundary knots.
- `basis_matrix::Matrix{T}`: Precomputed basis evaluation matrix (`length(horizons) × n_basis`).
- `horizons::Vector{T}`: Evaluation points where the basis is evaluated.
"""
struct BSplineBasis{T<:AbstractFloat}
    degree::Int
    n_interior_knots::Int
    knots::Vector{T}
    basis_matrix::Matrix{T}
    horizons::Vector{T}

    function BSplineBasis{T}(degree::Int, n_interior_knots::Int, knots::Vector{T},
                             basis_matrix::Matrix{T}, horizons::AbstractVector{<:Real}) where {T<:AbstractFloat}
        degree >= 0 || throw(ArgumentError(
            "BSplineBasis: degree must be non-negative, got degree=$degree — pass degree ≥ 0."))
        n_interior_knots >= 0 || throw(ArgumentError(
            "BSplineBasis: n_interior_knots must be non-negative, got n_interior_knots=$n_interior_knots — pass n_interior_knots ≥ 0."))
        n_basis = n_interior_knots + degree + 1
        size(basis_matrix, 2) == n_basis || throw(DimensionMismatch(
            "BSplineBasis: basis_matrix column count ($(size(basis_matrix, 2))) must equal n_basis=$n_basis (n_interior_knots + degree + 1)."))
        size(basis_matrix, 1) == length(horizons) || throw(DimensionMismatch(
            "BSplineBasis: basis_matrix row count ($(size(basis_matrix, 1))) must equal length(horizons)=$(length(horizons))."))
        new{T}(degree, n_interior_knots, knots, basis_matrix, Vector{T}(horizons))
    end
end

n_basis(basis::BSplineBasis) = basis.n_interior_knots + basis.degree + 1

# =============================================================================
# Smooth LP Model Type (Barnichon & Brownlees 2019)
# =============================================================================

"""
    SmoothLPModel{T} <: AbstractLPModel

Smooth Local Projection with B-spline basis (Barnichon & Brownlees 2019).

The IRF is parameterized as ``\\beta(h) = \\sum_j \\theta_j B_j(h)`` where ``B_j`` are
B-spline basis functions.

# Fields
- `Y::Matrix{T}`: Response data matrix (`T_obs × n`).
- `shock_var::Int`: Shock variable column index.
- `response_vars::Vector{Int}`: Response variable column indices.
- `horizon::Int`: Maximum impulse response horizon.
- `lags::Int`: Number of control lags.
- `spline_basis::BSplineBasis{T}`: B-spline basis configuration.
- `theta::Matrix{T}`: Spline coefficients (`n_basis × n_response`).
- `vcov_theta::Matrix{T}`: Covariance matrix of vectorized `theta`.
- `lambda::T`: Smoothing roughness penalty parameter.
- `irf_values::Matrix{T}`: Smoothed IRF point estimates (`(H + 1) × n_response`).
- `irf_se::Matrix{T}`: Standard errors of the smoothed IRF (`(H + 1) × n_response`).
- `residuals::Matrix{T}`: Pooled residuals across horizons.
- `T_eff::Int`: Pooled observation count ``\\sum_h (T - h - p)`` across horizons.
- `cov_estimator::AbstractCovarianceEstimator`: Robust covariance estimator used.
- `varnames::Vector{String}`: Variable names for columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct SmoothLPModel{T<:AbstractFloat} <: AbstractLPModel
    Y::Matrix{T}
    shock_var::Int
    response_vars::Vector{Int}
    horizon::Int
    lags::Int
    spline_basis::BSplineBasis{T}
    theta::Matrix{T}
    vcov_theta::Matrix{T}
    lambda::T
    irf_values::Matrix{T}
    irf_se::Matrix{T}
    residuals::Matrix{T}
    T_eff::Int  # pooled Σ_h (T−h−p); name kept for API stability (#536)
    cov_estimator::AbstractCovarianceEstimator
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}

    function SmoothLPModel{T}(Y::Matrix{T}, shock_var::Int, response_vars::Vector{Int},
                              horizon::Int, lags::Int, spline_basis::BSplineBasis{T},
                              theta::Matrix{T}, vcov_theta::Matrix{T}, lambda::T,
                              irf_values::Matrix{T}, irf_se::Matrix{T}, residuals::Matrix{T},
                              T_eff::Int, cov_estimator::AbstractCovarianceEstimator,
                              varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                              dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        n = size(Y, 2)
        1 <= shock_var <= n || throw(ArgumentError(
            "SmoothLPModel: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
        all(1 .<= response_vars .<= n) || throw(ArgumentError(
            "SmoothLPModel: response_vars=$response_vars contains indices outside 1:$n — pass indices within 1:$n."))
        lambda >= 0 || throw(ArgumentError(
            "SmoothLPModel: smoothing penalty lambda must be non-negative, got lambda=$lambda — set lambda ≥ 0."))
        size(theta, 1) == n_basis(spline_basis) || throw(DimensionMismatch(
            "SmoothLPModel: theta row count ($(size(theta, 1))) must equal n_basis(spline_basis)=$(n_basis(spline_basis))."))
        size(theta, 2) == length(response_vars) || throw(DimensionMismatch(
            "SmoothLPModel: theta column count ($(size(theta, 2))) must equal length(response_vars)=$(length(response_vars))."))
        new{T}(Y, shock_var, response_vars, horizon, lags, spline_basis, theta,
               vcov_theta, lambda, irf_values, irf_se, residuals, T_eff, cov_estimator, varnames, dates)
    end
end

# =============================================================================
# State Transition Type
# =============================================================================

"""
    StateTransition{T}

Smooth state transition function for state-dependent Local Projections, defaulting to
``F(z_t) = (1 + \\exp(-\\gamma (z_t - c)))^{-1}`` (increasing in `z`: ``F \\to 1`` for high/expansion states).

# Fields
- `state_var::Vector{T}`: State variable series.
- `gamma::T`: Transition smoothness parameter (`> 0`; higher values produce sharper transitions).
- `threshold::T`: Transition threshold `c`.
- `method::Symbol`: Transition function type (`:logistic`, `:exponential`, or `:indicator`).
- `F_values::Vector{T}`: Precomputed transition function weights.
"""
struct StateTransition{T<:AbstractFloat}
    state_var::Vector{T}
    gamma::T
    threshold::T
    method::Symbol
    F_values::Vector{T}

    function StateTransition(state_var::AbstractVector{T}, gamma::Real, threshold::Real,
                             method::Symbol=:logistic) where {T<:AbstractFloat}
        g_T = T(gamma)
        c_T = T(threshold)
        g_T > 0 || throw(ArgumentError(
            "StateTransition: smoothness parameter gamma must be positive, got gamma=$gamma — pass gamma > 0."))
        method ∉ (:logistic, :exponential, :indicator) && throw(ArgumentError(
            "StateTransition: unknown transition method :$method — choose :logistic, :exponential, or :indicator."))

        sv = Vector{T}(state_var)
        # Compute F values
        F_values = if method == :logistic
            @. one(T) / (one(T) + exp(-g_T * (sv - c_T)))
        elseif method == :exponential
            @. 1 - exp(-g_T * (sv - c_T)^2)
        else  # :indicator
            T.(sv .>= c_T)
        end

        new{T}(sv, g_T, c_T, method, F_values)
    end
end

# =============================================================================
# State-Dependent LP Model Type (Auerbach & Gorodnichenko 2013)
# =============================================================================

"""
    StateLPModel{T} <: AbstractLPModel

State-dependent Local Projection (Auerbach & Gorodnichenko 2013):
``y_{t+h} = F(z_{t-1})[\\alpha_E + \\beta_E \\cdot \\text{shock}_t + \\dots] + (1 - F(z_{t-1}))[\\alpha_R + \\beta_R \\cdot \\text{shock}_t + \\dots]``,
where ``F(z)`` is a smooth transition function separating expansion (`E`, high `z`) and recession (`R`, low `z`).

# Fields
- `Y::Matrix{T}`: Response data matrix (`T_obs × n`).
- `shock_var::Int`: Shock variable column index.
- `response_vars::Vector{Int}`: Response variable column indices.
- `horizon::Int`: Maximum impulse response horizon.
- `lags::Int`: Number of control lags per regime.
- `state::StateTransition{T}`: State transition configuration and weights.
- `B_expansion::Vector{Matrix{T}}`: Coefficient matrices in the expansion regime (per horizon).
- `B_recession::Vector{Matrix{T}}`: Coefficient matrices in the recession regime (per horizon).
- `residuals::Vector{Matrix{T}}`: Regression residuals per horizon.
- `vcov_expansion::Vector{Matrix{T}}`: Robust covariance matrices in the expansion regime (per horizon).
- `vcov_recession::Vector{Matrix{T}}`: Robust covariance matrices in the recession regime (per horizon).
- `vcov_diff::Vector{Matrix{T}}`: Robust covariance matrices for expansion-minus-recession differences (per horizon).
- `T_eff::Vector{Int}`: Effective sample sizes per horizon.
- `cov_estimator::AbstractCovarianceEstimator`: Robust covariance estimator used.
- `varnames::Vector{String}`: Variable names for columns of `Y`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct StateLPModel{T<:AbstractFloat} <: AbstractLPModel
    Y::Matrix{T}
    shock_var::Int
    response_vars::Vector{Int}
    horizon::Int
    lags::Int
    state::StateTransition{T}
    B_expansion::Vector{Matrix{T}}
    B_recession::Vector{Matrix{T}}
    residuals::Vector{Matrix{T}}
    vcov_expansion::Vector{Matrix{T}}
    vcov_recession::Vector{Matrix{T}}
    vcov_diff::Vector{Matrix{T}}
    T_eff::Vector{Int}
    cov_estimator::AbstractCovarianceEstimator
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}

    function StateLPModel{T}(Y::Matrix{T}, shock_var::Int, response_vars::Vector{Int},
                             horizon::Int, lags::Int, state::StateTransition{T},
                             B_expansion::Vector{Matrix{T}}, B_recession::Vector{Matrix{T}},
                             residuals::Vector{Matrix{T}}, vcov_expansion::Vector{Matrix{T}},
                             vcov_recession::Vector{Matrix{T}}, vcov_diff::Vector{Matrix{T}},
                             T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                             varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                             dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        n = size(Y, 2)
        1 <= shock_var <= n || throw(ArgumentError(
            "StateLPModel: shock_var=$shock_var is out of bounds for $n variables — choose an index in 1:$n."))
        all(1 .<= response_vars .<= n) || throw(ArgumentError(
            "StateLPModel: response_vars=$response_vars contains indices outside 1:$n — pass indices within 1:$n."))
        length(state.state_var) == size(Y, 1) || throw(DimensionMismatch(
            "StateLPModel: state.state_var length ($(length(state.state_var))) must equal Y row count ($(size(Y, 1))) — align state_var with Y."))
        length(B_expansion) == horizon + 1 || throw(DimensionMismatch(
            "StateLPModel: length(B_expansion)=$(length(B_expansion)) does not match horizon + 1 = $(horizon + 1)."))
        length(B_recession) == horizon + 1 || throw(DimensionMismatch(
            "StateLPModel: length(B_recession)=$(length(B_recession)) does not match horizon + 1 = $(horizon + 1)."))
        new{T}(Y, shock_var, response_vars, horizon, lags, state, B_expansion,
               B_recession, residuals, vcov_expansion, vcov_recession, vcov_diff,
               T_eff, cov_estimator, varnames, dates)
    end
end

# =============================================================================
# Propensity Score Configuration
# =============================================================================

"""
    PropensityScoreConfig{T}
    PropensityScoreConfig(; method=:logit, trimming=(0.01, 0.99), normalize=true)

Configuration for propensity score estimation and inverse propensity weighting (IPW).

# Fields
- `method::Symbol`: Propensity score model link (`:logit` or `:probit`).
- `trimming::Tuple{T,T}`: `(lower, upper)` bounds used to trim estimated propensity scores.
- `normalize::Bool`: Whether to normalize IPW weights within treatment and control groups.

# Keyword Arguments
- `method::Symbol=:logit`: Binary choice model (`:logit` or `:probit`).
- `trimming::Tuple{<:Real,<:Real}=(0.01, 0.99)`: Lower and upper propensity clipping bounds.
- `normalize::Bool=true`: Enable within-group Hajek weight normalization.
"""
struct PropensityScoreConfig{T<:AbstractFloat}
    method::Symbol
    trimming::Tuple{T,T}
    normalize::Bool

    function PropensityScoreConfig{T}(method::Symbol, trimming::Tuple{T,T},
                                       normalize::Bool) where {T<:AbstractFloat}
        method ∉ (:logit, :probit) && throw(ArgumentError(
            "PropensityScoreConfig: unknown method :$method — choose :logit or :probit."))
        (0 <= trimming[1] < trimming[2] <= 1) || throw(ArgumentError(
            "PropensityScoreConfig: trimming=$trimming must satisfy 0 ≤ lower < upper ≤ 1 — provide a valid probability interval."))
        new{T}(method, trimming, normalize)
    end
end

function PropensityScoreConfig(; method::Symbol=:logit,
                                 trimming::Tuple{<:Real,<:Real}=(0.01, 0.99),
                                 normalize::Bool=true)
    PropensityScoreConfig{Float64}(method, (Float64(trimming[1]), Float64(trimming[2])), normalize)
end

# =============================================================================
# Propensity Score LP Model Type (Angrist et al. 2018)
# =============================================================================

"""
    PropensityLPModel{T} <: AbstractLPModel

Local Projection with Inverse Propensity Weighting or Doubly Robust adjustment
(Angrist, Jordà & Kuersteiner 2018), estimating Average Treatment Effects (ATE) across horizons.

# Fields
- `Y::Matrix{T}`: Response data matrix (`T_obs × n`).
- `treatment::Vector{Bool}`: Binary treatment indicator vector.
- `response_vars::Vector{Int}`: Response variable column indices.
- `covariates::Matrix{T}`: Covariate matrix used for propensity estimation.
- `horizon::Int`: Maximum impulse response horizon.
- `propensity_scores::Vector{T}`: Estimated propensity scores ``P(D_t = 1 \\mid X_t)``.
- `ipw_weights::Vector{T}`: Inverse propensity weights.
- `B::Vector{Matrix{T}}`: IPW-weighted regression coefficients per horizon.
- `residuals::Vector{Matrix{T}}`: Regression residuals per horizon.
- `vcov::Vector{Matrix{T}}`: Robust covariance matrices per horizon.
- `ate::Matrix{T}`: Estimated Average Treatment Effects (`(H + 1) × n_response`).
- `ate_se::Matrix{T}`: Standard errors of the ATE estimates (`(H + 1) × n_response`).
- `config::PropensityScoreConfig{T}`: Propensity score and trimming configuration.
- `T_eff::Vector{Int}`: Effective sample sizes per horizon.
- `cov_estimator::AbstractCovarianceEstimator`: Robust covariance estimator used.
- `varnames::Vector{String}`: Variable names for columns of `Y`.
- `estimator::Symbol`: Estimator variant (`:ipw` or `:doubly_robust`).
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct PropensityLPModel{T<:AbstractFloat} <: AbstractLPModel
    Y::Matrix{T}
    treatment::Vector{Bool}
    response_vars::Vector{Int}
    covariates::Matrix{T}
    horizon::Int
    propensity_scores::Vector{T}
    ipw_weights::Vector{T}
    B::Vector{Matrix{T}}
    residuals::Vector{Matrix{T}}
    vcov::Vector{Matrix{T}}
    ate::Matrix{T}  # (H+1) × n_response
    ate_se::Matrix{T}
    config::PropensityScoreConfig{T}
    T_eff::Vector{Int}
    cov_estimator::AbstractCovarianceEstimator
    varnames::Vector{String}
    estimator::Symbol  # :ipw or :doubly_robust (#533)
    dates::Union{Nothing,Vector{String}}

    function PropensityLPModel{T}(Y::Matrix{T}, treatment::AbstractVector{Bool}, response_vars::Vector{Int},
                                  covariates::Matrix{T}, horizon::Int, propensity_scores::Vector{T},
                                  ipw_weights::Vector{T}, B::Vector{Matrix{T}},
                                  residuals::Vector{Matrix{T}}, vcov::Vector{Matrix{T}},
                                  ate::Matrix{T}, ate_se::Matrix{T}, config::PropensityScoreConfig{T},
                                  T_eff::Vector{Int}, cov_estimator::AbstractCovarianceEstimator,
                                  varnames::Vector{String}=["y$i" for i in 1:size(Y,2)],
                                  estimator::Symbol=:ipw,
                                  dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        n = size(Y, 2)
        length(treatment) == size(Y, 1) || throw(DimensionMismatch(
            "PropensityLPModel: treatment length ($(length(treatment))) must equal Y row count ($(size(Y, 1)))."))
        all(1 .<= response_vars .<= n) || throw(ArgumentError(
            "PropensityLPModel: response_vars=$response_vars contains indices outside 1:$n — pass indices within 1:$n."))
        size(covariates, 1) == size(Y, 1) || throw(DimensionMismatch(
            "PropensityLPModel: covariates row count ($(size(covariates, 1))) must equal Y row count ($(size(Y, 1)))."))
        length(propensity_scores) == size(Y, 1) || throw(DimensionMismatch(
            "PropensityLPModel: propensity_scores length ($(length(propensity_scores))) must equal Y row count ($(size(Y, 1)))."))
        all(0 .<= propensity_scores .<= 1) || throw(ArgumentError(
            "PropensityLPModel: propensity_scores must lie in [0, 1], got range ($(minimum(propensity_scores)), $(maximum(propensity_scores))) — clamp or validate propensity score estimates."))
        size(ate, 1) == horizon + 1 || throw(DimensionMismatch(
            "PropensityLPModel: ate row count ($(size(ate, 1))) must equal horizon + 1 = $(horizon + 1)."))
        size(ate, 2) == length(response_vars) || throw(DimensionMismatch(
            "PropensityLPModel: ate column count ($(size(ate, 2))) must equal length(response_vars)=$(length(response_vars))."))
        estimator in (:ipw, :doubly_robust) || throw(ArgumentError(
            "PropensityLPModel: unknown estimator :$estimator — choose :ipw or :doubly_robust."))
        new{T}(Y, collect(Bool, treatment), response_vars, covariates, horizon, propensity_scores,
               ipw_weights, B, residuals, vcov, ate, ate_se, config, T_eff, cov_estimator, varnames,
               estimator, dates)
    end
end

n_treated(model::PropensityLPModel) = sum(model.treatment)
n_control(model::PropensityLPModel) = sum(.!model.treatment)


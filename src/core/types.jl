# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type hierarchy for MacroEconometricModels.jl - core abstract types.
"""


# =============================================================================
# Abstract Types - Data Containers
# =============================================================================

"""
    AbstractMacroData

Abstract supertype for all MacroEconometricModels data containers.
Subtypes: `TimeSeriesData`, `PanelData`, `CrossSectionData`.
"""
abstract type AbstractMacroData end

# =============================================================================
# Abstract Types - Base Analysis Results
# =============================================================================

"""
    AbstractAnalysisResult

Abstract supertype for all innovation accounting and structural analysis results.
Provides a unified interface for accessing results from various methods (IRF, FEVD, HD).

Subtypes should implement:
- `point_estimate(result)` - return point estimate
- `has_uncertainty(result)` - return true if uncertainty bounds available
- `uncertainty_bounds(result)` - return (lower, upper) bounds if available
"""
abstract type AbstractAnalysisResult end

"""
    AbstractFrequentistResult <: AbstractAnalysisResult

Frequentist analysis results with point estimates and optional confidence intervals.
"""
abstract type AbstractFrequentistResult <: AbstractAnalysisResult end

"""
    AbstractBayesianResult <: AbstractAnalysisResult

Bayesian analysis results with posterior quantiles and means.
"""
abstract type AbstractBayesianResult <: AbstractAnalysisResult end

# =============================================================================
# Abstract Types - Model Types
# =============================================================================

"""Abstract supertype for Vector Autoregression models."""
abstract type AbstractVARModel <: StatsAPI.RegressionModel end

"""Abstract supertype for Bayesian prior specifications."""
abstract type AbstractPrior end

"""Abstract supertype for factor models (static and dynamic)."""
abstract type AbstractFactorModel <: StatsAPI.StatisticalModel end

"""Abstract supertype for multivariate normality test results."""
abstract type AbstractNormalityTest <: StatsAPI.HypothesisTest end

"""Abstract supertype for non-Gaussian SVAR identification results."""
abstract type AbstractNonGaussianSVAR end

"""Abstract supertype for univariate volatility models (ARCH/GARCH/SV)."""
abstract type AbstractVolatilityModel <: StatsAPI.RegressionModel end

"""Abstract supertype for multivariate GARCH models (CCC/DCC/BEKK) — EV-16 (#424)."""
abstract type AbstractMGARCHModel <: StatsAPI.RegressionModel end

"""Abstract supertype for trend-cycle decomposition filter results."""
abstract type AbstractFilterResult end

"""Abstract supertype for nowcasting models (DFM, BVAR, Bridge)."""
abstract type AbstractNowcastModel <: StatsAPI.StatisticalModel end

"""Abstract supertype for DSGE models."""
abstract type AbstractDSGEModel <: StatsAPI.StatisticalModel end

"""
    AbstractForecastResult{T<:AbstractFloat}

Abstract supertype for all forecast result types. Subtypes:
`ARIMAForecast`, `VolatilityForecast`, `LPForecast`, `VECMForecast`, `FactorForecast`.

All subtypes have at least a `horizon::Int` field.
"""
abstract type AbstractForecastResult{T<:AbstractFloat} end

# =============================================================================
# Forecast Accessor Functions
# =============================================================================

"""
    point_forecast(f::AbstractForecastResult)

Return the point forecast values (Vector or Matrix).

Most subtypes store the point forecast in a `.forecast` field; this default
accessor returns that field.  Overrides exist for `VECMForecast` (`.levels`)
and `FactorForecast` (`.observables`).
"""
point_forecast(f::AbstractForecastResult) = f.forecast

"""
    lower_bound(f::AbstractForecastResult)

Return the lower confidence interval bound.

Most subtypes store this in `.ci_lower`; an override exists for
`FactorForecast` (`.observables_lower`).
"""
lower_bound(f::AbstractForecastResult) = f.ci_lower

"""
    upper_bound(f::AbstractForecastResult)

Return the upper confidence interval bound.

Most subtypes store this in `.ci_upper`; an override exists for
`FactorForecast` (`.observables_upper`).
"""
upper_bound(f::AbstractForecastResult) = f.ci_upper

"""
    forecast_horizon(f::AbstractForecastResult)

Return the forecast horizon (number of steps ahead).
"""
forecast_horizon(f::AbstractForecastResult) = f.horizon

# =============================================================================
# Abstract Types - Analysis Result Types
# =============================================================================

"""Abstract supertype for impulse response function results."""
abstract type AbstractImpulseResponse <: AbstractAnalysisResult end

"""Abstract supertype for forecast error variance decomposition results."""
abstract type AbstractFEVD <: AbstractAnalysisResult end

# =============================================================================
# Abstract Types - Nonlinear Time Series Models
# =============================================================================

"""
    AbstractNonlinearTSModel <: StatsAPI.StatisticalModel

Abstract supertype for regime-switching / nonlinear univariate time series models.

Subtypes: `ThresholdModel` (threshold autoregression / SETAR). The scaffold is
shared by later smooth-transition (STAR) and Markov-switching models, which extend
this hierarchy without re-scaffolding.
"""
abstract type AbstractNonlinearTSModel <: StatsAPI.StatisticalModel end

# =============================================================================
# Abstract Types - State-Space Models (EV-37, #445)
# =============================================================================

"""
    AbstractStateSpaceModel{T<:AbstractFloat} <: StatsAPI.StatisticalModel

Abstract supertype for public linear-Gaussian state-space models — a documented
front end over the consolidated Kalman kernel (`src/core/kalman_kernel.jl`).

Subtypes: `StateSpaceModel` (general single-block observation/state system with
prediction-error-decomposition MLE, filtering, RTS smoothing, and forecasting).
"""
abstract type AbstractStateSpaceModel{T<:AbstractFloat} <: StatsAPI.StatisticalModel end

# =============================================================================
# Abstract Types - Structural Macro Models (DSL-01, #997)
# =============================================================================

"""
    AbstractStructuralModel <: StatsAPI.StatisticalModel

Abstract supertype for structural macroeconomic models (`Economy`, rational
inattention models, heterogeneous-agent economies, and external extensions).
"""
abstract type AbstractStructuralModel <: StatsAPI.StatisticalModel end

"""
    AbstractStructuralSolution

Abstract supertype for solved structural model dynamics (perturbation, projection,
sequence-space Jacobian, rational inattention, or global solutions).
"""
abstract type AbstractStructuralSolution end

"""
    AbstractSteadyState

Abstract supertype for structural model steady-state solutions.
"""
abstract type AbstractSteadyState end

"""
    AbstractTransition

Abstract supertype for deterministic transition paths (perfect foresight,
MIT-shock sequence-space transitions, and dynamic rational inattention paths).
"""
abstract type AbstractTransition end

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

Abstract supertype for all structured economic data containers in `MacroEconometricModels`.

Provides a common interface for variable naming, sample metadata, transformation tracking,
and tabular display across time-series, panel, and cross-sectional datasets.

# See Also
[`TimeSeriesData`](@ref), [`PanelData`](@ref), [`CrossSectionData`](@ref)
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

Abstract supertype for frequentist innovation accounting and structural analysis results.

Subtypes store point estimates together with optional analytical, bootstrap, or delta-method
confidence intervals accessible via [`point_estimate`](@ref), [`has_uncertainty`](@ref),
and [`uncertainty_bounds`](@ref).

# See Also
[`AbstractAnalysisResult`](@ref), [`AbstractBayesianResult`](@ref)
"""
abstract type AbstractFrequentistResult <: AbstractAnalysisResult end

"""
    AbstractBayesianResult <: AbstractAnalysisResult

Abstract supertype for Bayesian innovation accounting and structural analysis results.

Subtypes store posterior point estimates (medians or means) together with posterior
quantile arrays accessible via [`point_estimate`](@ref), [`has_uncertainty`](@ref),
and [`uncertainty_bounds`](@ref).

# See Also
[`AbstractAnalysisResult`](@ref), [`AbstractFrequentistResult`](@ref)
"""
abstract type AbstractBayesianResult <: AbstractAnalysisResult end

# =============================================================================
# Abstract Types - Model Types
# =============================================================================

"""
    AbstractVARModel <: StatsAPI.RegressionModel

Abstract supertype for frequentist and Bayesian Vector Autoregression models.

Subtypes implement `StatsAPI` regression accessors (`coef`, `residuals`, `predict`, `nobs`)
and feed into structural identification, impulse response, FEVD, and forecasting workflows.

# See Also
[`VARModel`](@ref), [`BVARPosterior`](@ref), [`estimate_var`](@ref)
"""
abstract type AbstractVARModel <: StatsAPI.RegressionModel end

"""
    AbstractPrior

Abstract supertype for Bayesian prior specifications across VAR, BVAR, and structural models.

Concrete subtypes parameterize shrinkage, prior means, and covariance structures such as
Minnesota, Normal-Inverse-Wishart, or independent normal priors.

# See Also
[`MinnesotaHyperparameters`](@ref), [`estimate_bvar`](@ref)
"""
abstract type AbstractPrior end

"""
    AbstractFactorModel <: StatsAPI.StatisticalModel

Abstract supertype for static, dynamic, generalized dynamic, and quantile factor models.

Subtypes extract common latent factors and factor loadings from high-dimensional macroeconomic
panels and support forecasting, scree diagnostics, and structural factor analysis.

# See Also
[`FactorModel`](@ref), [`DynamicFactorModel`](@ref), [`estimate_factors`](@ref)
"""
abstract type AbstractFactorModel <: StatsAPI.StatisticalModel end

"""
    AbstractNormalityTest <: StatsAPI.HypothesisTest

Abstract supertype for univariate and multivariate residual normality hypothesis tests.

Concrete subtypes store test statistics, degrees of freedom, and p-values for skewness,
kurtosis, and joint Gaussianity checks on model residuals.

# See Also
[`NormalityTestResult`](@ref), [`test_jarque_bera`](@ref), [`test_mardia`](@ref)
"""
abstract type AbstractNormalityTest <: StatsAPI.HypothesisTest end

"""
    AbstractNonGaussianSVAR

Abstract supertype for statistical structural VAR identification results exploiting
non-Gaussianity or heteroskedasticity.

Subtypes recover structural impact matrices without recursive zero restrictions via ICA,
non-Gaussian MLE, higher-order moments, or regime volatility shifts.

# See Also
[`ICASVARResult`](@ref), [`NonGaussianMLResult`](@ref), [`identify_fastica`](@ref)
"""
abstract type AbstractNonGaussianSVAR end

"""
    AbstractVolatilityModel <: StatsAPI.RegressionModel

Abstract supertype for univariate conditional volatility models including ARCH, GARCH,
EGARCH, GJR-GARCH, GARCH-MIDAS, and stochastic volatility specifications.

Subtypes store estimated volatility parameters, filtered conditional variance paths, and
standardized residuals for forecasting and risk evaluation.

# See Also
[`ARCHModel`](@ref), [`GARCHModel`](@ref), [`SVModel`](@ref)
"""
abstract type AbstractVolatilityModel <: StatsAPI.RegressionModel end

"""
    AbstractMGARCHModel <: StatsAPI.RegressionModel

Abstract supertype for multivariate conditional covariance models including CCC-GARCH,
DCC-GARCH, and BEKK-GARCH specifications.

Subtypes store univariate volatility margins, dynamic conditional covariance matrices,
and multivariate likelihood diagnostics.

# See Also
[`AbstractVolatilityModel`](@ref), [`MGARCHModel`](@ref), [`estimate_dcc`](@ref), [`estimate_bekk`](@ref)
"""
abstract type AbstractMGARCHModel <: StatsAPI.RegressionModel end

"""
    AbstractFilterResult

Abstract supertype for macroeconomic trend-cycle decomposition and seasonal adjustment
filter results.

Subtypes separate an observed series into trend, cycle, and optional seasonal components
for business-cycle analysis and plotting.

# See Also
[`HPFilterResult`](@ref), [`HamiltonFilterResult`](@ref), [`BaxterKingFilterResult`](@ref)
"""
abstract type AbstractFilterResult end

"""
    AbstractNowcastModel <: StatsAPI.StatisticalModel

Abstract supertype for mixed-frequency nowcasting models including dynamic factor models,
mixed-frequency BVARs, and bridge equations.

Subtypes handle ragged-edge monthly and quarterly releases to produce real-time nowcasts
and news decompositions.

# See Also
[`NowcastDFM`](@ref), [`NowcastBVAR`](@ref), [`NowcastBridge`](@ref)
"""
abstract type AbstractNowcastModel <: StatsAPI.StatisticalModel end

"""
    AbstractDSGEModel <: StatsAPI.StatisticalModel

Abstract supertype for dynamic stochastic general equilibrium (DSGE) model specifications.

Subtypes encapsulate equilibrium equations, calibration parameters, steady-state solvers,
and perturbation or projection solution workflows.

# See Also
[`AbstractStructuralModel`](@ref), [`AbstractStructuralSolution`](@ref)
"""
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

# Keyword Arguments
- `conf_level`: nominal confidence or credible level in `(0, 1)` (e.g. `0.68`, `0.90`, `0.95`).
"""
lower_bound(f::AbstractForecastResult) = f.ci_lower

"""
    upper_bound(f::AbstractForecastResult)

Return the upper confidence interval bound.

Most subtypes store this in `.ci_upper`; an override exists for
`FactorForecast` (`.observables_upper`).

# Keyword Arguments
- `conf_level`: nominal confidence or credible level in `(0, 1)` (e.g. `0.68`, `0.90`, `0.95`).
"""
upper_bound(f::AbstractForecastResult) = f.ci_upper

"""
    forecast_horizon(f::AbstractForecastResult) -> Int

Return the forecast horizon (number of steps ahead) stored on a forecast result.

# Arguments
- `f::AbstractForecastResult`: forecast result object carrying a `.horizon` field.

# Returns
- `Int`: number of forecast periods ahead.

# See Also
[`AbstractForecastResult`](@ref), [`point_forecast`](@ref), [`lower_bound`](@ref), [`upper_bound`](@ref)
"""
forecast_horizon(f::AbstractForecastResult) = f.horizon

# =============================================================================
# Abstract Types - Analysis Result Types
# =============================================================================

"""
    AbstractImpulseResponse <: AbstractAnalysisResult

Abstract supertype for frequentist, Bayesian, local-projection, and structural impulse
response function results.

Subtypes store horizon-by-variable-by-shock responses and optional uncertainty bands
compatible with [`point_estimate`](@ref), [`report`](@ref), and [`plot_result`](@ref).

# See Also
[`ImpulseResponse`](@ref), [`BayesianImpulseResponse`](@ref), [`LPImpulseResponse`](@ref)
"""
abstract type AbstractImpulseResponse <: AbstractAnalysisResult end

"""
    AbstractFEVD <: AbstractAnalysisResult

Abstract supertype for frequentist, Bayesian, local-projection, and spectral forecast
error variance decomposition results.

Subtypes store variance share arrays across horizons, response variables, and structural
shocks compatible with [`report`](@ref) and [`plot_result`](@ref).

# See Also
[`FEVD`](@ref), [`BayesianFEVD`](@ref), [`LPFEVD`](@ref)
"""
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

Abstract supertype for structural macroeconomic models, including unified `Economy`
specifications, rational inattention models, heterogeneous-agent economies, and external
extensions.

Subtypes define equilibrium conditions and calibration structures that can be solved into
an [`AbstractStructuralSolution`](@ref) or [`AbstractSteadyState`](@ref).

# See Also
[`AbstractStructuralSolution`](@ref), [`AbstractSteadyState`](@ref), [`AbstractTransition`](@ref)
"""
abstract type AbstractStructuralModel <: StatsAPI.StatisticalModel end

"""
    AbstractStructuralSolution

Abstract supertype for solved structural model dynamics across perturbation, projection,
sequence-space Jacobian, rational inattention, and global solution methods.

Subtypes store policy functions, transition matrices, or Jacobians used for impulse
responses, simulation, and Bayesian or GMM estimation.

# See Also
[`AbstractStructuralModel`](@ref), [`AbstractSteadyState`](@ref), [`AbstractTransition`](@ref)
"""
abstract type AbstractStructuralSolution end

"""
    AbstractSteadyState

Abstract supertype for deterministic and stationary-distribution steady-state solutions
of structural macroeconomic models.

Subtypes hold equilibrium levels, prices, and distributional objects produced before
computing linearized or global dynamics.

# See Also
[`AbstractStructuralModel`](@ref), [`AbstractStructuralSolution`](@ref)
"""
abstract type AbstractSteadyState end

"""
    AbstractTransition

Abstract supertype for deterministic transition paths in structural macroeconomic models.

Covers perfect-foresight paths, MIT-shock sequence-space transitions, and dynamic
rational inattention transition equilibria between steady states.

# See Also
[`AbstractStructuralModel`](@ref), [`AbstractStructuralSolution`](@ref), [`AbstractSteadyState`](@ref)
"""
abstract type AbstractTransition end

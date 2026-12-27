# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Domain Dispatch for default_ci_level (CI-01 / #936)
# =============================================================================
# Loaded after all model and result types are defined, before `summary.jl`,
# `core/tables.jl`, and `plotting/*.jl`.

# ── Microeconometric, cross-sectional, discrete-choice, count, micro-panel,
#    RDD, GMM/SMM, systems, and non-LP DiD types → DEFAULT_CI_MICRO (0.90) ───
const _MICRO_CI_TYPES = (
    RegModel,
    RobustRegModel,
    LogitModel,
    ProbitModel,
    OrderedLogitModel,
    OrderedProbitModel,
    MultinomialLogitModel,
    PoissonModel,
    NegBinModel,
    TobitModel,
    TruncRegModel,
    HeckmanModel,
    QuantileRegModel,
    RDDResult,
    MarginalEffects,
    MultinomialMarginalEffects,
    OddsRatio,
    RILogitModel,
    WildClusterBootstrap,
    AndersonRubinCI,
    AndersonRubinTest,
    KernelRegression,
    PanelRegModel,
    PanelIVModel,
    PanelLogitModel,
    PanelProbitModel,
    QuantileFactorPanelModel,
    SURModel,
    ThreeSLSModel,
    GMMModel,
    SMMModel,
    DIDResult,
    EventStudyLP,
    LPDiDResult,
    HonestDiDResult,
    PretrendTestResult,
    MIPooledModel,
)

for MT in _MICRO_CI_TYPES
    @eval default_ci_level(::Type{<:$MT}) = DEFAULT_CI_MICRO
end

# ── Stored-level result instances honor their estimation-time CI level ────────
default_ci_level(r::RDDResult) = Float64(r.level)
default_ci_level(r::DIDResult) = Float64(r.conf_level)
default_ci_level(r::EventStudyLP) = Float64(r.conf_level)
default_ci_level(r::LPDiDResult) = Float64(r.conf_level)
default_ci_level(r::HonestDiDResult) = Float64(r.conf_level)
default_ci_level(me::MarginalEffects) = Float64(me.conf_level)
default_ci_level(me::MultinomialMarginalEffects) = Float64(me.conf_level)
default_ci_level(r::OddsRatio) = Float64(r.conf_level)
default_ci_level(m::QuantileRegModel) = Float64(1 - m.alpha)
default_ci_level(m::ThresholdModel) = Float64(m.gamma_ci_level)
default_ci_level(r::BaiPerronResult) = Float64(r.conf_level)
default_ci_level(r::CorTestResult) = Float64(r.conf_level)
default_ci_level(m::MIPooledModel) = Float64(m.conf_level)
default_ci_level(r::AndersonRubinCI) = Float64(r.level)
default_ci_level(r::WildClusterBootstrap) = Float64(r.level)
default_ci_level(r::LPIVARBand) = Float64(r.level)
default_ci_level(r::NARDLMultipliers) = Float64(r.level)
default_ci_level(r::RobustBayesResult) = Float64(r.level)
default_ci_level(r::LPImpulseResponse) = Float64(r.conf_level)
default_ci_level(r::LPFEVD) = Float64(r.conf_level)
default_ci_level(r::LPForecast) = Float64(r.conf_level)
default_ci_level(r::QuantileImpulseResponse) = Float64(r.conf_level)
default_ci_level(fc::ARIMAForecast) = Float64(fc.conf_level)
default_ci_level(fc::BVARForecast) = Float64(fc.conf_level)
default_ci_level(fc::ConditionalForecast) = Float64(fc.conf_level)
default_ci_level(fc::FactorForecast) = Float64(fc.conf_level)
default_ci_level(fc::MIDASForecast) = Float64(fc.conf_level)
default_ci_level(fc::MSForecast) = Float64(fc.conf_level)
default_ci_level(fc::STARForecast) = Float64(fc.conf_level)
default_ci_level(fc::ThresholdForecast) = Float64(fc.conf_level)
default_ci_level(fc::VARForecast) = Float64(fc.conf_level)
default_ci_level(fc::VECMForecast) = Float64(fc.conf_level)
default_ci_level(fc::VolatilityForecast) = Float64(fc.conf_level)
# `ARDLBoundsTest.level` and `StabilityResult.level` store significance alpha (e.g. 0.05)
default_ci_level(r::ARDLBoundsTest) = Float64(1 - r.level)
default_ci_level(r::StabilityResult) = Float64(1 - r.level)

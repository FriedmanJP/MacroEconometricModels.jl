# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions and StatsAPI interface for Stochastic Volatility models.
"""

# =============================================================================
# SV Model Type
# =============================================================================

"""
    SVModel{T} <: AbstractVolatilityModel

Stochastic Volatility model (Taylor 1986), estimated via Kim-Shephard-Chib (1998) Gibbs sampler:
    yₜ = exp(hₜ/2) εₜ,       εₜ ~ N(0,1)
    hₜ = μ + φ(hₜ₋₁ - μ) + σ_η ηₜ,  ηₜ ~ N(0,1)

# Fields
- `y::Vector{T}`: Original data
- `h_draws::Matrix{T}`: Posterior draws of latent log-volatilities (n_samples × n_obs)
- `mu_post::Vector{T}`: Posterior draws of μ (log-variance level)
- `phi_post::Vector{T}`: Posterior draws of φ (persistence)
- `sigma_eta_post::Vector{T}`: Posterior draws of σ_η (volatility of volatility)
- `volatility_mean::Vector{T}`: Posterior mean of exp(hₜ) at each time t
- `volatility_quantiles::Matrix{T}`: Quantiles of exp(hₜ) (T × n_quantiles)
- `quantile_levels::Vector{T}`: Quantile levels (default `[0.16, 0.5, 0.84]`, `DEFAULT_QUANTILES_MACRO`)
- `dist::Symbol`: Error distribution (`:normal` or `:student_t`)
- `leverage::Bool`: Whether leverage effect was estimated
- `n_samples::Int`: Number of posterior samples
- `manifest::Union{ReproManifest,Nothing}`: Provenance record when `estimate_sv` was called with `seed=`; `reproduce(m)` re-runs from that seed
"""
struct SVModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    h_draws::Matrix{T}          # n_samples × n_obs
    mu_post::Vector{T}
    phi_post::Vector{T}
    sigma_eta_post::Vector{T}
    volatility_mean::Vector{T}
    volatility_quantiles::Matrix{T}
    quantile_levels::Vector{T}
    dist::Symbol
    leverage::Bool
    n_samples::Int
    manifest::Union{ReproManifest,Nothing}
end

SVModel{T}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
           volatility_quantiles, quantile_levels, dist, leverage, n_samples;
           manifest=nothing) where {T<:AbstractFloat} =
    SVModel{T}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
               volatility_quantiles, quantile_levels, dist, leverage, n_samples, manifest)
SVModel(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
        volatility_quantiles, quantile_levels, dist, leverage, n_samples;
        manifest=nothing) =
    SVModel{eltype(y)}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
                       volatility_quantiles, quantile_levels, dist, leverage, n_samples;
                       manifest=manifest)

# Accessors needed by _show_volatility_model
# SVModel doesn't have omega/alpha/beta, so we define mu/omega for display compatibility
function persistence(m::SVModel{T}) where {T}
    mean(m.phi_post)
end

function unconditional_variance(m::SVModel{T}) where {T}
    mu = mean(m.mu_post)
    exp(mu)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

"""Number of observations."""
StatsAPI.nobs(m::SVModel) = length(m.y)

"""Posterior mean coefficients `[μ, φ, σ_η]`."""
StatsAPI.coef(m::SVModel) = [mean(m.mu_post), mean(m.phi_post), mean(m.sigma_eta_post)]

"""Posterior standard deviations `[std(μ), std(φ), std(σ_η)]`."""
StatsAPI.stderror(m::SVModel) = [std(m.mu_post), std(m.phi_post), std(m.sigma_eta_post)]

"""Standardized residuals ``y_t / \\sqrt{\\hat{\\sigma}^2_t}``."""
StatsAPI.residuals(m::SVModel) = m.y ./ sqrt.(m.volatility_mean)

"""Posterior mean volatility series ``\\hat{\\sigma}^2_t``."""
StatsAPI.predict(m::SVModel) = m.volatility_mean

"""`false` — SV models are nonlinear."""
StatsAPI.islinear(::SVModel) = false

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::SVModel{T}; conf_level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(conf_level)
    q_lo, q_med, q_hi = _conf_level_to_quantiles(lv)

    posts = (m.mu_post, m.phi_post, m.sigma_eta_post)
    pnames = String["μ", "φ", "σ_η"]
    means = T[mean(p) for p in posts]
    stds = T[std(p) for p in posts]
    q_lo_vals = T[quantile(p, q_lo) for p in posts]
    q_med_vals = T[quantile(p, q_med) for p in posts]
    q_hi_vals = T[quantile(p, q_hi) for p in posts]

    title = "Stochastic Volatility Model"
    m.leverage && (title *= " (with leverage)")
    m.dist === :student_t && (title *= " (Student-t)")

    # Specification first, then the parameter estimates (package-wide section order). (S5/T169)
    info_data = Any[
        "Observations"     nobs(m);
        "Posterior samples" m.n_samples;
        "Distribution"     _label(m.dist);
        "Leverage"         _yesno(m.leverage);
        "Persistence (φ̄)" _fmt(mean(m.phi_post));
        "Unconditional σ²" _fmt(unconditional_variance(m))
    ]
    _pretty_table(io, info_data;
        title = title,
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    _bayesian_summary_table(io, "Parameters", pnames, means, stds,
                            q_lo_vals, q_med_vals, q_hi_vals; conf_level=lv)
    _manifest_footer(io, m.manifest)
end

"""
    report([io::IO,] m::SVModel; conf_level=DEFAULT_CI_MACRO, repro=false)

Print a posterior summary table for a fitted [`SVModel`](@ref), including model
specification, persistence, unconditional variance, and posterior parameter quantiles.

# Arguments
- `io::IO`: Optional output stream (defaults to `stdout`).
- `m::SVModel`: Fitted stochastic volatility model.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MACRO`: Credible interval coverage level (default `0.68`).
- `repro::Bool=false`: Include reproducibility manifest footer when `true`.
"""
report(io::IO, m::SVModel; conf_level::Real=DEFAULT_CI_MACRO, repro::Bool=false) =
    (show(IOContext(io, :repro => repro), m; conf_level=conf_level); nothing)
report(m::SVModel; conf_level::Real=DEFAULT_CI_MACRO, repro::Bool=false) =
    report(stdout, m; conf_level=conf_level, repro=repro)

test_sign_bias(m::SVModel) = test_sign_bias(residuals(m))

function _volatility_nyblom_scores(m::SVModel)
    throw(ArgumentError(
        "test_nyblom requires a frequentist MLE volatility model with per-observation score contributions; " *
        "SVModel is estimated via Bayesian MCMC and does not admit an MLE score matrix."))
end

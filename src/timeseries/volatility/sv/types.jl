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
- `rho_post::Vector{T}`: Posterior draws of leverage correlation ρ (empty when `leverage=false`)
- `nu_post::Vector{T}`: Posterior draws of Student-t degrees of freedom ν (empty when `dist=:normal`)
- `manifest::Union{ReproManifest,Nothing}`: Provenance record when `estimate_sv` was called with `seed=`; `reproduce(m)` re-runs from that seed
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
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
    rho_post::Vector{T}
    nu_post::Vector{T}
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

SVModel{T}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
           volatility_quantiles, quantile_levels, dist, leverage, n_samples;
           rho_post=T[], nu_post=T[], dates=nothing, manifest=nothing) where {T<:AbstractFloat} =
    SVModel{T}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
               volatility_quantiles, quantile_levels, dist, leverage, n_samples,
               rho_post, nu_post, dates, manifest)
SVModel{T}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
           volatility_quantiles, quantile_levels, dist, leverage, n_samples,
           rho_post::Vector{T}, nu_post::Vector{T},
           manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    SVModel{T}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
               volatility_quantiles, quantile_levels, dist, leverage, n_samples,
               rho_post, nu_post, nothing, manifest)
SVModel(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
        volatility_quantiles, quantile_levels, dist, leverage, n_samples;
        rho_post=eltype(y)[], nu_post=eltype(y)[], dates=nothing, manifest=nothing) =
    SVModel{eltype(y)}(y, h_draws, mu_post, phi_post, sigma_eta_post, volatility_mean,
                       volatility_quantiles, quantile_levels, dist, leverage, n_samples,
                       rho_post, nu_post, dates, manifest)

# Accessors needed by _show_volatility_model
# SVModel doesn't have omega/alpha/beta, so we define mu/omega for display compatibility
function persistence(m::SVModel{T}) where {T}
    mean(m.phi_post)
end

function halflife(m::SVModel{T}) where {T}
    p = persistence(m)
    (p <= zero(p) || p >= one(p)) && return T(Inf)
    return log(T(0.5)) / log(p)
end

function unconditional_variance(m::SVModel{T}) where {T}
    mu = mean(m.mu_post)
    phi = mean(m.phi_post)
    sigma_eta = mean(m.sigma_eta_post)
    abs(phi) >= one(T) && return T(Inf)
    # Exact log-normal expectation E[exp(h_t)] = exp(μ + σ_η² / (2(1 - φ²)))
    exp(mu + sigma_eta^2 / (T(2) * (one(T) - phi^2)))
end

function _sv_param_draws(m::SVModel{T}) where {T}
    cols = Vector{T}[m.mu_post, m.phi_post, m.sigma_eta_post]
    if m.leverage && !isempty(m.rho_post)
        push!(cols, m.rho_post)
    end
    if m.dist === :student_t && !isempty(m.nu_post)
        push!(cols, m.nu_post)
    end
    return cols
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

"""Number of observations."""
StatsAPI.nobs(m::SVModel) = length(m.y)

"""Posterior mean coefficients `[μ, φ, σ_η]` (plus `ρ` if `leverage=true` and `ν` if `dist=:student_t`)."""
StatsAPI.coef(m::SVModel{T}) where {T} = T[mean(c) for c in _sv_param_draws(m)]

"""Posterior standard deviations matching [`coef`](@ref)."""
StatsAPI.stderror(m::SVModel{T}) where {T} = T[std(c) for c in _sv_param_draws(m)]

"""Posterior covariance matrix matching [`coef`](@ref)."""
function StatsAPI.vcov(m::SVModel{T}) where {T}
    cols = _sv_param_draws(m)
    M = reduce(hcat, cols)
    return Matrix{T}(cov(M; dims=1))
end

"""Standardized residuals ``y_t / \\sqrt{\\hat{\\sigma}^2_t}``."""
StatsAPI.residuals(m::SVModel) = m.y ./ sqrt.(m.volatility_mean)

"""Posterior mean volatility series ``\\hat{\\sigma}^2_t``."""
StatsAPI.predict(m::SVModel) = m.volatility_mean

"""`false` — SV models are nonlinear."""
StatsAPI.islinear(::SVModel) = false

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, m::SVModel{T}; conf_level::Real=get(io, :conf_level, default_ci_level(m))) where {T}
    lv = _validate_conf_level(conf_level)
    q_lo, q_med, q_hi = _conf_level_to_quantiles(lv)

    posts = Vector{T}[m.mu_post, m.phi_post, m.sigma_eta_post]
    pnames = String["μ", "φ", "σ_η"]
    if m.leverage && !isempty(m.rho_post)
        push!(posts, m.rho_post)
        push!(pnames, "ρ")
    end
    if m.dist === :student_t && !isempty(m.nu_post)
        push!(posts, m.nu_post)
        push!(pnames, "ν")
    end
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

function test_arch_lm(m::SVModel, q::Int=5)
    q < 1 && throw(ArgumentError("Number of lags q must be ≥ 1"))
    z = residuals(m)
    length(z) < 2 * q + 2 && throw(ArgumentError(
        "Need at least 2q + 2 = $(2 * q + 2) observations for ARCH-LM($q) (got n=$(length(z)); n_eff = n - q must exceed q + 1)"))
    _arch_lm_core(z .^ 2, q)
end

test_ljung_box_squared(m::SVModel; lags::Int=10) = test_ljung_box_squared(residuals(m); lags=lags)

function _volatility_nyblom_scores(m::SVModel)
    throw(ArgumentError(
        "test_nyblom requires a frequentist MLE volatility model with per-observation score contributions; " *
        "SVModel is estimated via Bayesian MCMC and does not admit an MLE score matrix."))
end

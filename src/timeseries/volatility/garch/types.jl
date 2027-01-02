# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions and StatsAPI interface for GARCH, EGARCH, and GJR-GARCH models.
"""

# =============================================================================
# GARCH Model Type
# =============================================================================

"""
    GARCHModel{T} <: AbstractVolatilityModel

GARCH(p,q) model (Bollerslev 1986):
σ²ₜ = ω + α₁ε²ₜ₋₁ + ... + αqε²ₜ₋q + β₁σ²ₜ₋₁ + ... + βpσ²ₜ₋p

# Fields
- `y::Vector{T}`: Original data
- `p::Int`: GARCH order (lagged variances)
- `q::Int`: ARCH order (lagged squared residuals)
- `mu::T`: Mean (intercept)
- `omega::T`: Variance intercept (ω > 0)
- `alpha::Vector{T}`: ARCH coefficients [α₁, ..., αq]
- `beta::Vector{T}`: GARCH coefficients [β₁, ..., βp]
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
- `param_vcov::Matrix{T}`: Cached QMLE sandwich covariance in optimization (transform) space
- `dist::Symbol`: Innovation distribution (`:normal`, `:student_t`, or `:ged`)
- `shape::T`: Innovation distribution shape parameter (degrees of freedom for `:student_t`, tail shape for `:ged`, `NaN` for `:normal`)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Constructors
- `GARCHModel{T}(...; dist=:normal, shape=T(NaN))`: constructs a `GARCHModel` with trailing keywords `dist::Symbol=:normal` and `shape::Real=T(NaN)`.
"""
struct GARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    alpha::Vector{T}
    beta::Vector{T}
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
    param_vcov::Matrix{T}
    dist::Symbol
    shape::T
    dates::Union{Nothing,Vector{String}}

    # `dist`/`shape`/`dates` are trailing keywords with defaults, so every existing positional
    # construction site keeps working. `shape` is `NaN` under the Gaussian likelihood,
    # where there is no shape parameter to report.
    function GARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
                           standardized_residuals, residuals, fitted, loglik, aic, bic,
                           method, converged, iterations, param_vcov;
                           dist::Symbol=:normal, shape::Real=T(NaN),
                           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        new{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
               standardized_residuals, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, param_vcov, dist, T(shape), dates)
    end
end

GARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
              standardized_residuals, residuals, fitted, loglik, aic, bic,
              method, converged, iterations, param_vcov, dist::Symbol, shape::Real,
              dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    GARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
                  standardized_residuals, residuals, fitted, loglik, aic, bic,
                  method, converged, iterations, param_vcov;
                  dist=dist, shape=shape, dates=dates)

GARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T,
           alpha::Vector{T}, beta::Vector{T},
           conditional_variance::Vector{T}, standardized_residuals::Vector{T},
           residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
           method::Symbol, converged::Bool, iterations::Int,
           param_vcov::Matrix{T}, dist::Symbol, shape::T,
           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    GARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
                  standardized_residuals, residuals, fitted, loglik, aic, bic,
                  method, converged, iterations, param_vcov;
                  dist=dist, shape=shape, dates=dates)

# =============================================================================
# EGARCH Model Type
# =============================================================================

"""
    EGARCHModel{T} <: AbstractVolatilityModel

EGARCH(p,q) model (Nelson 1991):
log(σ²ₜ) = ω + Σαᵢ(|zₜ₋ᵢ| - E|zₜ₋ᵢ|) + Σγᵢzₜ₋ᵢ + Σβⱼlog(σ²ₜ₋ⱼ)

The log specification ensures σ² > 0 without parameter constraints,
and γᵢ captures leverage effects (typically γ < 0).

# Fields
- `y::Vector{T}`: Original data
- `p::Int`: GARCH order (lagged log variances)
- `q::Int`: ARCH order (lagged standardized innovations)
- `mu::T`: Conditional mean intercept
- `omega::T`: Log-variance intercept
- `alpha::Vector{T}`: Magnitude news coefficients `[α₁, ..., αq]`
- `gamma::Vector{T}`: Asymmetric leverage coefficients `[γ₁, ..., γq]`
- `beta::Vector{T}`: Lagged log-variance coefficients `[β₁, ..., βp]`
- `conditional_variance::Vector{T}`: Estimated conditional variances σ²ₜ
- `standardized_residuals::Vector{T}`: Standardized residuals zₜ = εₜ / σₜ
- `residuals::Vector{T}`: Raw residuals εₜ = yₜ - μ
- `fitted::Vector{T}`: Fitted mean values
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of optimizer iterations
- `param_vcov::Matrix{T}`: Cached QMLE sandwich covariance in optimization space
- `dist::Symbol`: Innovation distribution (`:normal`, `:student_t`, or `:ged`)
- `shape::T`: Innovation distribution shape parameter (`NaN` for `:normal`)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Constructors
- `EGARCHModel{T}(...; dist=:normal, shape=T(NaN))`: constructs an `EGARCHModel` with trailing keywords `dist::Symbol=:normal` and `shape::Real=T(NaN)`.
"""
struct EGARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    alpha::Vector{T}
    gamma::Vector{T}
    beta::Vector{T}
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
    param_vcov::Matrix{T}
    dist::Symbol
    shape::T
    dates::Union{Nothing,Vector{String}}

    # Trailing keywords with defaults, so existing positional call sites are unchanged.
    function EGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance, standardized_residuals, residuals, fitted, loglik, aic, bic, method, converged, iterations, param_vcov;
                           dist::Symbol=:normal, shape::Real=T(NaN),
                           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        new{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance, standardized_residuals, residuals, fitted, loglik, aic, bic, method, converged, iterations, param_vcov, dist, T(shape), dates)
    end
end

EGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance,
               standardized_residuals, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, param_vcov, dist::Symbol, shape::Real,
               dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    EGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance,
                   standardized_residuals, residuals, fitted, loglik, aic, bic,
                   method, converged, iterations, param_vcov;
                   dist=dist, shape=shape, dates=dates)

EGARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T,
            alpha::Vector{T}, gamma::Vector{T}, beta::Vector{T},
            conditional_variance::Vector{T}, standardized_residuals::Vector{T},
            residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
            method::Symbol, converged::Bool, iterations::Int,
            param_vcov::Matrix{T}, dist::Symbol, shape::T,
            dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    EGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance,
                   standardized_residuals, residuals, fitted, loglik, aic, bic,
                   method, converged, iterations, param_vcov;
                   dist=dist, shape=shape, dates=dates)

# =============================================================================
# GJR-GARCH Model Type
# =============================================================================

"""
    GJRGARCHModel{T} <: AbstractVolatilityModel

GJR-GARCH(p,q) model (Glosten, Jagannathan & Runkle 1993):
σ²ₜ = ω + Σ(αᵢ + γᵢI(εₜ₋ᵢ < 0))ε²ₜ₋ᵢ + Σβⱼσ²ₜ₋ⱼ

γᵢ > 0 means negative shocks increase variance more than positive shocks.

# Fields
- `y::Vector{T}`: Original data
- `p::Int`: GARCH order (lagged variances)
- `q::Int`: ARCH order (lagged squared residuals)
- `mu::T`: Conditional mean intercept
- `omega::T`: Variance intercept (ω > 0)
- `alpha::Vector{T}`: Symmetric ARCH coefficients `[α₁, ..., αq]`
- `gamma::Vector{T}`: Asymmetric leverage coefficients `[γ₁, ..., γq]`
- `beta::Vector{T}`: GARCH coefficients `[β₁, ..., βp]`
- `conditional_variance::Vector{T}`: Estimated conditional variances σ²ₜ
- `standardized_residuals::Vector{T}`: Standardized residuals zₜ = εₜ / σₜ
- `residuals::Vector{T}`: Raw residuals εₜ = yₜ - μ
- `fitted::Vector{T}`: Fitted mean values
- `loglik::T`: Log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `method::Symbol`: Estimation method
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of optimizer iterations
- `param_vcov::Matrix{T}`: Cached QMLE sandwich covariance in optimization space
- `dist::Symbol`: Innovation distribution (`:normal`, `:student_t`, or `:ged`)
- `shape::T`: Innovation distribution shape parameter (`NaN` for `:normal`)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Constructors
- `GJRGARCHModel{T}(...; dist=:normal, shape=T(NaN))`: constructs a `GJRGARCHModel` with trailing keywords `dist::Symbol=:normal` and `shape::Real=T(NaN)`.
"""
struct GJRGARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    alpha::Vector{T}
    gamma::Vector{T}
    beta::Vector{T}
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
    param_vcov::Matrix{T}
    dist::Symbol
    shape::T
    dates::Union{Nothing,Vector{String}}

    # Trailing keywords with defaults, so existing positional call sites are unchanged.
    function GJRGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance, standardized_residuals, residuals, fitted, loglik, aic, bic, method, converged, iterations, param_vcov;
                           dist::Symbol=:normal, shape::Real=T(NaN),
                           dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
        new{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance, standardized_residuals, residuals, fitted, loglik, aic, bic, method, converged, iterations, param_vcov, dist, T(shape), dates)
    end
end

GJRGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance,
                 standardized_residuals, residuals, fitted, loglik, aic, bic,
                 method, converged, iterations, param_vcov, dist::Symbol, shape::Real,
                 dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    GJRGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance,
                     standardized_residuals, residuals, fitted, loglik, aic, bic,
                     method, converged, iterations, param_vcov;
                     dist=dist, shape=shape, dates=dates)

GJRGARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T,
              alpha::Vector{T}, gamma::Vector{T}, beta::Vector{T},
              conditional_variance::Vector{T}, standardized_residuals::Vector{T},
              residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
              method::Symbol, converged::Bool, iterations::Int,
              param_vcov::Matrix{T}, dist::Symbol, shape::T,
              dates::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat} =
    GJRGARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, conditional_variance,
                     standardized_residuals, residuals, fitted, loglik, aic, bic,
                     method, converged, iterations, param_vcov;
                     dist=dist, shape=shape, dates=dates)

# =============================================================================
# GARCH-MIDAS Model Type (EV-02, #410)
# =============================================================================

"""
    GARCHMIDASModel{T} <: AbstractVolatilityModel

GARCH-MIDAS model (Engle, Ghysels & Sohn 2013) decomposing the conditional
variance of a high-frequency return `r_{i,t}` into a **short-run** unit-mean
GARCH(1,1) component `g_{i,t}` and a slowly-moving **long-run** component `τ_t`
driven by a MIDAS-weighted low-frequency covariate:

    σ²_{i,t} = τ_t · g_{i,t}
    g_{i,t}  = (1−α−β) + α (r_{i−1,t}−μ)²/τ_{i−1} + β g_{i−1,t}
    τ_t      = exp( m + θ · Σ_{k=1}^{K} φ_k(w) · X_{t−k} )

where `i` indexes the high-frequency observation, `t` its low-frequency block,
`X` is a macro level/volatility series (`rv=:macro`) or realized variance
(`rv=:realized`), and `φ_k(w)` are Beta MIDAS weights (`_midas_weights([1,w], K,
:beta2)`, monotone decaying, summing to 1). The short-run innovation is scaled by
`√τ` so `g` has unconditional mean 1 (τ carries the variance level).

# Fields
- `y::Vector{T}` — full high-frequency return series (untrimmed)
- `x_lf::Vector{T}` — low-frequency driver as supplied (empty for `rv=:realized`)
- `mu::T` — conditional mean μ
- `alpha::T` / `beta::T` — short-run ARCH/GARCH coefficients (α+β<1)
- `m_const::T` — long-run intercept m
- `theta::T` — MIDAS slope θ
- `w::T` — Beta weight shape (w>1 ⇒ monotone decaying)
- `weights::Vector{T}` — realized weight curve φ(ŵ), length `K` (sums to 1)
- `tau::Vector{T}` — long-run component per retained HF obs
- `g::Vector{T}` — short-run component per retained HF obs (unit-mean)
- `conditional_variance::Vector{T}` — total σ² = τ·g per retained HF obs
- `ret_idx::Vector{Int}` — indices into `y` of the retained (non-ragged) HF obs
- `residuals::Vector{T}` — retained raw residuals r−μ
- `standardized_residuals::Vector{T}` — z = (r−μ)/√σ²
- `variance_ratio::T` — VR = Var(log τ)/Var(log σ²), long-run variation share
- `K::Int` — number of MIDAS lags
- `m::Int` — high-to-low frequency ratio (HF obs per LF block)
- `n_blocks::Int` — number of complete low-frequency blocks
- `rv::Symbol` — `:macro` or `:realized`
- `span::Symbol` — `:fixed` (calendar-block τ) or `:rolling` (rolling-RV τ)
- `loglik::T` / `aic::T` / `bic::T`
- `method::Symbol` — estimation method (`:qmle`)
- `converged::Bool` / `iterations::Int`
- `param_vcov::Matrix{T}` — 6×6 QMLE sandwich covariance in optimization space,
  ordered `[μ, log α, log β, m, θ, w̃]`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# References
- Engle, Ghysels & Sohn (2013). *Review of Economics and Statistics* 95(3), 776-797.
"""
struct GARCHMIDASModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    x_lf::Vector{T}
    mu::T
    alpha::T
    beta::T
    m_const::T
    theta::T
    w::T
    weights::Vector{T}
    tau::Vector{T}
    g::Vector{T}
    conditional_variance::Vector{T}
    ret_idx::Vector{Int}
    residuals::Vector{T}
    standardized_residuals::Vector{T}
    variance_ratio::T
    K::Int
    m::Int
    n_blocks::Int
    rv::Symbol
    span::Symbol
    loglik::T
    aic::T
    bic::T
    method::Symbol
    converged::Bool
    iterations::Int
    param_vcov::Matrix{T}
    dates::Union{Nothing,Vector{String}}
end

GARCHMIDASModel{T}(y, x_lf, mu, alpha, beta, m_const, theta, w, weights, tau, g,
                   conditional_variance, ret_idx, residuals, standardized_residuals,
                   variance_ratio, K, m, n_blocks, rv, span, loglik, aic, bic,
                   method, converged, iterations, param_vcov) where {T<:AbstractFloat} =
    GARCHMIDASModel{T}(y, x_lf, mu, alpha, beta, m_const, theta, w, weights, tau, g,
                       conditional_variance, ret_idx, residuals, standardized_residuals,
                       variance_ratio, K, m, n_blocks, rv, span, loglik, aic, bic,
                       method, converged, iterations, param_vcov, nothing)

GARCHMIDASModel(y::Vector{T}, x_lf::Vector{T}, mu::T, alpha::T, beta::T, m_const::T,
                theta::T, w::T, weights::Vector{T}, tau::Vector{T}, g::Vector{T},
                conditional_variance::Vector{T}, ret_idx::Vector{Int},
                residuals::Vector{T}, standardized_residuals::Vector{T},
                variance_ratio::T, K::Int, m::Int, n_blocks::Int, rv::Symbol,
                span::Symbol, loglik::T, aic::T, bic::T, method::Symbol,
                converged::Bool, iterations::Int,
                param_vcov::Matrix{T}) where {T<:AbstractFloat} =
    GARCHMIDASModel{T}(y, x_lf, mu, alpha, beta, m_const, theta, w, weights, tau, g,
                       conditional_variance, ret_idx, residuals, standardized_residuals,
                       variance_ratio, K, m, n_blocks, rv, span, loglik, aic, bic,
                       method, converged, iterations, param_vcov, nothing)

"""
    GARCHMIDASForecast{T<:AbstractFloat} <: AbstractForecastResult{T}

Out-of-sample `h`-step-ahead conditional variance forecast returned by
`forecast(m::GARCHMIDASModel, h)`.

# Fields
- `forecast::Vector{T}`: total conditional variance forecast `τ · g` (length `h`)
- `long_run::Vector{T}`: long-run variance component `τ` (length `h`)
- `short_run::Vector{T}`: short-run mean-reverting component `g` (length `h`)
- `horizon::Int`: forecast horizon `h`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct GARCHMIDASForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Vector{T}
    long_run::Vector{T}
    short_run::Vector{T}
    horizon::Int
    dates::Union{Nothing,Vector{String}}
end

GARCHMIDASForecast{T}(forecast, long_run, short_run, horizon) where {T<:AbstractFloat} =
    GARCHMIDASForecast{T}(forecast, long_run, short_run, horizon, nothing)

GARCHMIDASForecast(forecast::Vector{T}, long_run::Vector{T}, short_run::Vector{T},
                   horizon::Int) where {T<:AbstractFloat} =
    GARCHMIDASForecast{T}(forecast, long_run, short_run, horizon, nothing)

point_forecast(fc::GARCHMIDASForecast) = fc.forecast
point_estimate(fc::GARCHMIDASForecast) = fc.forecast
has_uncertainty(::GARCHMIDASForecast) = false
uncertainty_bounds(::GARCHMIDASForecast) = nothing
lower_bound(::GARCHMIDASForecast) = nothing
upper_bound(::GARCHMIDASForecast) = nothing

function Base.show(io::IO, fc::GARCHMIDASForecast{T}) where {T}
    if get(io, :compact, false)
        print(io, "GARCHMIDASForecast{$T}(horizon=$(fc.horizon))")
        return nothing
    end
    data = Matrix{Any}(undef, fc.horizon, 4)
    for k in 1:fc.horizon
        data[k, 1] = k
        data[k, 2] = _fmt(fc.forecast[k])
        data[k, 3] = _fmt(fc.long_run[k])
        data[k, 4] = _fmt(fc.short_run[k])
    end
    _pretty_table(io, data;
        title = "GARCH-MIDAS Variance Forecast (h=$(fc.horizon))",
        column_labels = ["Horizon", "Total Var", "Long-Run τ", "Short-Run g"],
        alignment = [:r, :r, :r, :r])
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", fc::GARCHMIDASForecast) = show(io, fc)
report(fc::GARCHMIDASForecast) = show(stdout, fc)
report(io::IO, fc::GARCHMIDASForecast) = show(io, fc)

# =============================================================================
# FIGARCH / FIEGARCH Model Types (EV-14, #422)
# =============================================================================

"""
    FIGARCHModel{T} <: AbstractVolatilityModel

Fractionally-integrated GARCH(p,d,q) (Baillie, Bollerslev & Mikkelsen 1996). The
conditional variance follows an **ARCH(∞)** representation obtained by inverting
the fractional-difference operator:

    σ²ₜ = ω/(1−β(1)) + [1 − (1−β(L))⁻¹ φ(L)(1−L)ᵈ] ε²ₜ
        = ω* + Σ_{i≥1} λᵢ ε²_{t−i}

The λ-weights are built by convolving the `(1−L)ᵈ` fractional-difference weights
(`_frac_diff_weights`) with `φ(L)` and the inverse of `(1−β(L))`, then
truncating at `truncation` lags. The memory parameter `d ∈ (0,1)` gives the
hyperbolic decay `λᵢ ∝ i^{−1−d}` characteristic of long-memory volatility. As
`d → 0`, FIGARCH(1,0,1) collapses to GARCH(1,1) with `α = φ − β`.

Non-negativity of the λ-weights (Baillie–Bollerslev–Mikkelsen inequality
conditions) guarantees a well-defined variance process; a violation is **warned**
(not thrown) and the count of negative truncated weights is stored in
`n_neg_lambda`.

# Fields
- `y::Vector{T}`: Return series `r`
- `p::Int` / `q::Int`: GARCH `β(L)` order and ARCH `φ(L)` order
- `mu::T`: Conditional mean μ
- `omega::T`: Variance intercept ω (> 0); the ARCH(∞) intercept is `ω/(1−β(1))`
- `phi::Vector{T}`: `φ(L)` coefficients `[φ₁,…,φq]`
- `beta::Vector{T}`: `β(L)` coefficients `[β₁,…,βp]`
- `d::T`: Fractional integration order `d ∈ (0,1)`
- `lambda::Vector{T}`: Truncated ARCH(∞) weights `[λ₁,…,λ_trunc]`
- `conditional_variance::Vector{T}`: Fitted σ²ₜ
- `standardized_residuals::Vector{T}`: zₜ = εₜ/σₜ
- `residuals::Vector{T}`: εₜ = yₜ − μ
- `fitted::Vector{T}`: Fitted mean (constant μ)
- `loglik::T` / `aic::T` / `bic::T`: Fit statistics
- `truncation::Int`: ARCH(∞) truncation lag
- `n_neg_lambda::Int`: Number of negative truncated λ-weights (BBM violation count)
- `method::Symbol`: Estimation method (`:qmle`)
- `converged::Bool` / `iterations::Int`
- `param_vcov::Matrix{T}`: Cached Bollerslev–Wooldridge QMLE sandwich covariance in
  optimization (transform) space, ordered `[μ, log ω, logit φ, logit β, logit d]`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# References
- Baillie, Bollerslev & Mikkelsen (1996). *Journal of Econometrics* 74(1), 3–30.
"""
struct FIGARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    phi::Vector{T}
    beta::Vector{T}
    d::T
    lambda::Vector{T}
    conditional_variance::Vector{T}
    standardized_residuals::Vector{T}
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    truncation::Int
    n_neg_lambda::Int
    method::Symbol
    converged::Bool
    iterations::Int
    param_vcov::Matrix{T}
    dates::Union{Nothing,Vector{String}}
end

FIGARCHModel{T}(y, p, q, mu, omega, phi, beta, d, lambda, conditional_variance,
                standardized_residuals, residuals, fitted, loglik, aic, bic,
                truncation, n_neg_lambda, method, converged, iterations,
                param_vcov) where {T<:AbstractFloat} =
    FIGARCHModel{T}(y, p, q, mu, omega, phi, beta, d, lambda, conditional_variance,
                    standardized_residuals, residuals, fitted, loglik, aic, bic,
                    truncation, n_neg_lambda, method, converged, iterations,
                    param_vcov, nothing)

FIGARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T, phi::Vector{T},
             beta::Vector{T}, d::T, lambda::Vector{T},
             conditional_variance::Vector{T}, standardized_residuals::Vector{T},
             residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
             truncation::Int, n_neg_lambda::Int, method::Symbol,
             converged::Bool, iterations::Int,
             param_vcov::Matrix{T}) where {T<:AbstractFloat} =
    FIGARCHModel{T}(y, p, q, mu, omega, phi, beta, d, lambda, conditional_variance,
                    standardized_residuals, residuals, fitted, loglik, aic, bic,
                    truncation, n_neg_lambda, method, converged, iterations,
                    param_vcov, nothing)

"""
    FIEGARCHModel{T} <: AbstractVolatilityModel

Fractionally-integrated EGARCH (Bollerslev & Mikkelsen 1996) — the log-variance
long-memory analogue of FIGARCH:

    ln σ²ₜ = ω + (1−β(L))⁻¹ φ(L)(1−L)^{−d} g(z_{t−1})
           = ω + Σ_{j≥0} ψⱼ g(z_{t−1−j})

where `g(z) = θz + γ(|z| − E|z|)` is the EGARCH news function (θ the sign/leverage
term, γ the magnitude term) and `E|z| = √(2/π)` under Gaussianity. Because the log
variance is unconstrained, there is **no positivity constraint** — long memory
enters through `(1−L)^{−d}` (note the negative exponent), whose MA(∞) weights are
built from `_frac_diff_weights(−d, truncation)` convolved with `φ(L)/(1−β(L))`.

# Fields
- `y::Vector{T}`: Return series
- `p::Int`: GARCH `β(L)` order
- `q::Int`: ARCH `φ(L)` order
- `mu::T`: Conditional mean μ
- `omega::T`: Log-variance intercept ω
- `theta::T`: EGARCH sign/leverage coefficient θ
- `gamma::T`: EGARCH magnitude coefficient γ
- `phi::Vector{T}`: `φ(L)` coefficients `[φ₁,…,φq]`
- `beta::Vector{T}`: `β(L)` coefficients `[β₁,…,βp]`
- `d::T`: Fractional integration order `d ∈ (0, 0.5)` (covariance-stationary regime, Bollerslev & Mikkelsen 1996 Prop. 1)
- `psi::Vector{T}`: Truncated MA(∞) weights `[ψ₀,…,ψ_{trunc}]`
- `conditional_variance::Vector{T}`: Fitted conditional variances σ²ₜ
- `standardized_residuals::Vector{T}`: Standardized residuals zₜ = εₜ / σₜ
- `residuals::Vector{T}`: Raw residuals εₜ = yₜ − μ
- `fitted::Vector{T}`: Fitted mean values (constant μ)
- `loglik::T`: Maximized log-likelihood
- `aic::T`: Akaike Information Criterion
- `bic::T`: Bayesian Information Criterion
- `truncation::Int`: MA(∞) truncation lag
- `method::Symbol`: Estimation method (`:qmle`)
- `converged::Bool`: Whether optimization converged
- `iterations::Int`: Number of optimizer iterations
- `param_vcov::Matrix{T}`: Cached Bollerslev–Wooldridge QMLE sandwich covariance in optimization space, ordered `[μ, ω, θ, γ, logit φ, logit β, logit(2d)]`
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# References
- Bollerslev & Mikkelsen (1996). *Journal of Econometrics* 73(1), 151–184.
"""
struct FIEGARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    theta::T
    gamma::T
    phi::Vector{T}
    beta::Vector{T}
    d::T
    psi::Vector{T}
    conditional_variance::Vector{T}
    standardized_residuals::Vector{T}
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    truncation::Int
    method::Symbol
    converged::Bool
    iterations::Int
    param_vcov::Matrix{T}
    dates::Union{Nothing,Vector{String}}
end

FIEGARCHModel{T}(y, p, q, mu, omega, theta, gamma, phi, beta, d, psi,
                 conditional_variance, standardized_residuals, residuals, fitted,
                 loglik, aic, bic, truncation, method, converged, iterations,
                 param_vcov) where {T<:AbstractFloat} =
    FIEGARCHModel{T}(y, p, q, mu, omega, theta, gamma, phi, beta, d, psi,
                     conditional_variance, standardized_residuals, residuals, fitted,
                     loglik, aic, bic, truncation, method, converged, iterations,
                     param_vcov, nothing)

FIEGARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T, theta::T, gamma::T,
              phi::Vector{T}, beta::Vector{T}, d::T, psi::Vector{T},
              conditional_variance::Vector{T}, standardized_residuals::Vector{T},
              residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
              truncation::Int, method::Symbol, converged::Bool, iterations::Int,
              param_vcov::Matrix{T}) where {T<:AbstractFloat} =
    FIEGARCHModel{T}(y, p, q, mu, omega, theta, gamma, phi, beta, d, psi,
                     conditional_variance, standardized_residuals, residuals, fitted,
                     loglik, aic, bic, truncation, method, converged, iterations,
                     param_vcov, nothing)

# =============================================================================
# Type Accessors
# =============================================================================

arch_order(m::GARCHModel) = m.q
arch_order(m::EGARCHModel) = m.q
arch_order(m::GJRGARCHModel) = m.q

"""
    garch_order(m::AbstractVolatilityModel) -> Int

Return the GARCH order `p` (number of lagged conditional-variance terms) of a
fitted GARCH-family model.

# Arguments
- `m::AbstractVolatilityModel`: Fitted GARCH, EGARCH, GJR-GARCH, IGARCH, APARCH, FIGARCH, or FIEGARCH model.

# Returns
- `Int`: GARCH lag order `p`.

# See Also
[`arch_order`](@ref), [`persistence`](@ref)
"""
garch_order(m::GARCHModel) = m.p
garch_order(m::EGARCHModel) = m.p
garch_order(m::GJRGARCHModel) = m.p

persistence(m::GARCHModel) = sum(m.alpha) + sum(m.beta)
persistence(m::EGARCHModel) = sum(m.beta)
persistence(m::GJRGARCHModel) = sum(m.alpha) + sum(m.gamma) / 2 + sum(m.beta)

function halflife(m::Union{GARCHModel, EGARCHModel, GJRGARCHModel})
    p = persistence(m)
    p <= zero(p) && return Inf
    p >= one(p) && return Inf
    log(typeof(p)(0.5)) / log(p)
end

function unconditional_variance(m::GARCHModel)
    p = persistence(m)
    p >= one(p) && return typeof(m.omega)(Inf)
    m.omega / (one(p) - p)
end

function unconditional_variance(m::EGARCHModel{T}) where {T}
    # Nelson (1991) Theorem 2.1: E[σ²_t] = E[exp(log σ²_t)] accounts for Jensen's inequality.
    !_roots_inside_unit_circle(m.beta) && return T(Inf)
    sb = sum(m.beta)
    sb >= one(T) && return T(Inf)
    # Nelson (1991) Theorem 2.1: power-law Student-t shocks have infinite MGF, so E[σ²_t] = ∞
    # whenever any news/leverage coefficient is non-zero.
    if m.dist === :student_t && (any(!=(zero(T)), m.alpha) || any(!=(zero(T)), m.gamma))
        return T(Inf)
    end
    mu_log = m.omega / (one(T) - sb)

    # MA(∞) expansion: log σ²_t = μ_log + Σ_{k≥0} [ψ_{α,k}(|z_{t-1-k}| - E|z|) + ψ_{γ,k} z_{t-1-k}]
    K = 500
    psi_a = zeros(T, K + 1)
    psi_g = zeros(T, K + 1)
    k_eff = K
    @inbounds for k in 0:K
        pa = k < m.q ? m.alpha[k + 1] : zero(T)
        pg = k < m.q ? m.gamma[k + 1] : zero(T)
        for j in 1:min(m.p, k)
            pa += m.beta[j] * psi_a[k - j + 1]
            pg += m.beta[j] * psi_g[k - j + 1]
        end
        psi_a[k + 1] = pa
        psi_g[k + 1] = pg
        if k >= max(m.p, m.q) + 10 && max(abs(pa), abs(pg)) < T(1e-12)
            k_eff = k
            break
        end
    end

    Ez = _vol_expected_abs_z(m.dist, isfinite(m.shape) ? m.shape : zero(T))
    adj = zero(T)
    if m.dist === :normal
        # Exact Gaussian MGF product: log E[exp(a(|z|-E|z|) + g z)]
        std_norm = Distributions.Normal(0.0, 1.0)
        @inbounds for k in 0:k_eff
            a = psi_a[k + 1]
            g = psi_g[k + 1]
            (a == zero(T) && g == zero(T)) && continue
            c_pos = Float64(a + g)
            c_neg = Float64(a - g)
            t1 = 0.5 * c_pos^2 + Distributions.logcdf(std_norm, c_pos)
            t2 = 0.5 * c_neg^2 + Distributions.logcdf(std_norm, c_neg)
            m_ab = max(t1, t2)
            lse = m_ab + log(exp(t1 - m_ab) + exp(t2 - m_ab))
            adj += T(lse) - a * Ez
        end
    else
        # Second-order log-normal Jensen adjustment: +0.5 Var(log σ²_t)
        var_abs_z = max(one(T) - Ez^2, zero(T))
        @inbounds for k in 0:k_eff
            adj += T(0.5) * (psi_a[k + 1]^2 * var_abs_z + psi_g[k + 1]^2)
        end
    end
    val = mu_log + adj
    val > T(700) && return T(Inf)
    return exp(val)
end

function unconditional_variance(m::GJRGARCHModel)
    p = persistence(m)
    p >= one(p) && return typeof(m.omega)(Inf)
    m.omega / (one(p) - p)
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

"""Number of observations."""
StatsAPI.nobs(m::GARCHModel) = length(m.y)
"""Number of observations."""
StatsAPI.nobs(m::EGARCHModel) = length(m.y)
"""Number of observations."""
StatsAPI.nobs(m::GJRGARCHModel) = length(m.y)

"""Coefficient vector `[μ, ω, α₁, …, αq, β₁, …, βp]`."""
StatsAPI.coef(m::GARCHModel) = vcat(m.mu, m.omega, m.alpha, m.beta)
"""Coefficient vector `[μ, ω, α₁, …, αq, γ₁, …, γq, β₁, …, βp]`."""
StatsAPI.coef(m::EGARCHModel) = vcat(m.mu, m.omega, m.alpha, m.gamma, m.beta)
"""Coefficient vector `[μ, ω, α₁, …, αq, γ₁, …, γq, β₁, …, βp]`."""
StatsAPI.coef(m::GJRGARCHModel) = vcat(m.mu, m.omega, m.alpha, m.gamma, m.beta)

"""Raw residuals ``\\hat{\\varepsilon}_t``."""
StatsAPI.residuals(m::GARCHModel) = m.residuals
"""Raw residuals ``\\hat{\\varepsilon}_t``."""
StatsAPI.residuals(m::EGARCHModel) = m.residuals
"""Raw residuals ``\\hat{\\varepsilon}_t``."""
StatsAPI.residuals(m::GJRGARCHModel) = m.residuals

"""Conditional variance series ``\\hat{\\sigma}^2_t``."""
StatsAPI.predict(m::GARCHModel) = m.conditional_variance
"""Conditional variance series ``\\hat{\\sigma}^2_t``."""
StatsAPI.predict(m::EGARCHModel) = m.conditional_variance
"""Conditional variance series ``\\hat{\\sigma}^2_t``."""
StatsAPI.predict(m::GJRGARCHModel) = m.conditional_variance

"""Maximized log-likelihood."""
StatsAPI.loglikelihood(m::GARCHModel) = m.loglik
"""Maximized log-likelihood."""
StatsAPI.loglikelihood(m::EGARCHModel) = m.loglik
"""Maximized log-likelihood."""
StatsAPI.loglikelihood(m::GJRGARCHModel) = m.loglik

"""Akaike Information Criterion."""
StatsAPI.aic(m::GARCHModel) = m.aic
"""Akaike Information Criterion."""
StatsAPI.aic(m::EGARCHModel) = m.aic
"""Akaike Information Criterion."""
StatsAPI.aic(m::GJRGARCHModel) = m.aic

"""Bayesian Information Criterion."""
StatsAPI.bic(m::GARCHModel) = m.bic
"""Bayesian Information Criterion."""
StatsAPI.bic(m::EGARCHModel) = m.bic
"""Bayesian Information Criterion."""
StatsAPI.bic(m::GJRGARCHModel) = m.bic

"""Number of estimated parameters: `2 + q + p` plus distribution shape parameter (if non-normal)."""
StatsAPI.dof(m::GARCHModel) = 2 + m.q + m.p + _vol_dist_nparams(m.dist)
"""Number of estimated parameters: `2 + 2q + p` plus distribution shape parameter (if non-normal)."""
StatsAPI.dof(m::EGARCHModel) = 2 + 2 * m.q + m.p + _vol_dist_nparams(m.dist)
"""Number of estimated parameters: `2 + 2q + p` plus distribution shape parameter (if non-normal)."""
StatsAPI.dof(m::GJRGARCHModel) = 2 + 2 * m.q + m.p + _vol_dist_nparams(m.dist)

"""`false` — GARCH models are nonlinear."""
StatsAPI.islinear(::GARCHModel) = false
"""`false` — EGARCH models are nonlinear."""
StatsAPI.islinear(::EGARCHModel) = false
"""`false` — GJR-GARCH models are nonlinear."""
StatsAPI.islinear(::GJRGARCHModel) = false

"""Residual degrees of freedom."""
StatsAPI.dof_residual(m::GARCHModel) = length(m.residuals) - dof(m)
"""Residual degrees of freedom."""
StatsAPI.dof_residual(m::EGARCHModel) = length(m.residuals) - dof(m)
"""Residual degrees of freedom."""
StatsAPI.dof_residual(m::GJRGARCHModel) = length(m.residuals) - dof(m)

# =============================================================================
# Display
# =============================================================================

Base.show(io::IO, m::GARCHModel) =
    _show_volatility_model(io, "GARCH($(m.p),$(m.q)) Model", m; alpha=m.alpha, beta=m.beta)

Base.show(io::IO, m::EGARCHModel) =
    _show_volatility_model(io, "EGARCH($(m.p),$(m.q)) Model", m; alpha=m.alpha, gamma=m.gamma, beta=m.beta)

Base.show(io::IO, m::GJRGARCHModel) =
    _show_volatility_model(io, "GJR-GARCH($(m.p),$(m.q)) Model", m; alpha=m.alpha, gamma=m.gamma, beta=m.beta)

# =============================================================================
# GARCH-MIDAS accessors / StatsAPI / display (EV-02, #410)
# =============================================================================

"""Short-run persistence α+β of a GARCH-MIDAS model."""
persistence(m::GARCHMIDASModel) = m.alpha + m.beta

function halflife(m::GARCHMIDASModel)
    p = persistence(m)
    (p <= zero(p) || p >= one(p)) && return Inf
    log(typeof(p)(0.5)) / log(p)
end

"""Number of retained (non-ragged) high-frequency observations."""
StatsAPI.nobs(m::GARCHMIDASModel) = length(m.ret_idx)
"""Coefficient vector `[μ, α, β, m, θ, w]`."""
StatsAPI.coef(m::GARCHMIDASModel) = [m.mu, m.alpha, m.beta, m.m_const, m.theta, m.w]
"""Retained raw residuals ``r_{i,t}-\\mu``."""
StatsAPI.residuals(m::GARCHMIDASModel) = m.residuals
"""Total conditional variance series ``\\hat{\\sigma}^2 = \\tau g``."""
StatsAPI.predict(m::GARCHMIDASModel) = m.conditional_variance
"""Maximized (quasi) log-likelihood."""
StatsAPI.loglikelihood(m::GARCHMIDASModel) = m.loglik
"""Akaike Information Criterion."""
StatsAPI.aic(m::GARCHMIDASModel) = m.aic
"""Bayesian Information Criterion."""
StatsAPI.bic(m::GARCHMIDASModel) = m.bic
"""Number of estimated parameters: 6 `[μ, α, β, m, θ, w]`."""
StatsAPI.dof(::GARCHMIDASModel) = 6
"""Residual degrees of freedom."""
StatsAPI.dof_residual(m::GARCHMIDASModel) = length(m.ret_idx) - 6
"""`false` — GARCH-MIDAS is nonlinear."""
StatsAPI.islinear(::GARCHMIDASModel) = false

Base.show(io::IO, m::GARCHMIDASModel) = _show_garch_midas_header(io, m)

function _show_garch_midas_header(io::IO, m::GARCHMIDASModel{T}) where {T}
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    left_spec = Pair[
        "Sample (retained)"  => "1 – $(length(m.ret_idx))",
        "HF observations"    => length(m.y),
        "Retained obs"       => length(m.ret_idx),
        "LF blocks"          => m.n_blocks,
        "Persistence α+β"    => _fmt(persistence(m)),
        "Variance ratio"     => _fmt(m.variance_ratio),
        "Converged"          => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, "GARCH-MIDAS ($(m.rv), span=$(m.span), K=$(m.K), m=$(m.m))",
                       left_spec, right_spec; banner_warning=banner)

    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 6)
    end
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    sr_names = String["μ (mean)", "α (ARCH)", "β (GARCH)"]
    sr_vals = T[m.mu, m.alpha, m.beta]
    _coef_table(io, "Short-run parameters", sr_names, sr_vals, se[1:3];
                dist=:z, level=lv)
    lr_names = String["m (LR const)", "θ (MIDAS)", "w (Beta shape)"]
    lr_vals = T[m.m_const, m.theta, m.w]
    _coef_table(io, "Long-run (MIDAS) parameters", lr_names, lr_vals, se[4:6];
                dist=:z, level=lv)
    _sig_legend(io)
end

# =============================================================================
# FIGARCH / FIEGARCH accessors / StatsAPI / display (EV-14, #422)
# =============================================================================

arch_order(m::FIGARCHModel) = m.q
arch_order(m::FIEGARCHModel) = m.q
garch_order(m::FIGARCHModel) = m.p
garch_order(m::FIEGARCHModel) = m.p

"""Long-memory (fractional integration) parameter `d`, governing hyperbolic decay."""
persistence(m::FIGARCHModel) = m.d
persistence(m::FIEGARCHModel) = m.d

"""Fractional-integration order `d` (long-memory parameter)."""
frac_order(m::FIGARCHModel) = m.d
frac_order(m::FIEGARCHModel) = m.d

StatsAPI.nobs(m::FIGARCHModel) = length(m.y)
StatsAPI.nobs(m::FIEGARCHModel) = length(m.y)

"""Coefficient vector `[μ, ω, φ₁…φq, β₁…βp, d]`."""
StatsAPI.coef(m::FIGARCHModel) = vcat(m.mu, m.omega, m.phi, m.beta, m.d)
"""Coefficient vector `[μ, ω, θ, γ, φ₁…φq, β₁…βp, d]`."""
StatsAPI.coef(m::FIEGARCHModel) = vcat(m.mu, m.omega, m.theta, m.gamma, m.phi, m.beta, m.d)

StatsAPI.residuals(m::FIGARCHModel) = m.residuals
StatsAPI.residuals(m::FIEGARCHModel) = m.residuals
StatsAPI.predict(m::FIGARCHModel) = m.conditional_variance
StatsAPI.predict(m::FIEGARCHModel) = m.conditional_variance
StatsAPI.loglikelihood(m::FIGARCHModel) = m.loglik
StatsAPI.loglikelihood(m::FIEGARCHModel) = m.loglik
StatsAPI.aic(m::FIGARCHModel) = m.aic
StatsAPI.aic(m::FIEGARCHModel) = m.aic
StatsAPI.bic(m::FIGARCHModel) = m.bic
StatsAPI.bic(m::FIEGARCHModel) = m.bic

"""Number of estimated parameters: `3 + q + p` (μ, ω, φ, β, d)."""
StatsAPI.dof(m::FIGARCHModel) = 3 + m.q + m.p
"""Number of estimated parameters: `5 + q + p` (μ, ω, θ, γ, φ, β, d)."""
StatsAPI.dof(m::FIEGARCHModel) = 5 + m.q + m.p
StatsAPI.islinear(::FIGARCHModel) = false
StatsAPI.islinear(::FIEGARCHModel) = false
StatsAPI.dof_residual(m::FIGARCHModel) = length(m.residuals) - dof(m)
StatsAPI.dof_residual(m::FIEGARCHModel) = length(m.residuals) - dof(m)

Base.show(io::IO, m::FIGARCHModel) = _show_figarch_header(io, m)
Base.show(io::IO, m::FIEGARCHModel) = _show_fiegarch_header(io, m)

function _show_figarch_header(io::IO, m::FIGARCHModel{T}) where {T}
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    n_obs = length(m.y)
    left_spec = Pair[
        "Sample"         => "1 – $(n_obs)",
        "Observations"   => n_obs,
        "Memory d"       => _fmt(m.d),
        "Truncation K"   => m.truncation,
        "Neg. λ-weights" => m.n_neg_lambda,
        "Converged"      => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, "FIGARCH($(m.p),d,$(m.q)) Model  [ARCH(∞) truncation K=$(m.truncation)]",
                       left_spec, right_spec; banner_warning=banner)

    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 3 + m.q + m.p)
    end
    names = String["μ (mean)", "ω (intercept)"]
    vals = T[m.mu, m.omega]
    for i in 1:m.q; push!(names, "φ[$i]"); push!(vals, m.phi[i]); end
    for j in 1:m.p; push!(names, "β[$j]"); push!(vals, m.beta[j]); end
    push!(names, "d (frac. int.)"); push!(vals, m.d)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Parameter Estimates", names, vals, se; dist=:z, level=lv)
    m.n_neg_lambda > 0 && _show_note(io,
        "$(m.n_neg_lambda) negative λ-weight(s) — BBM non-negativity conditions violated.")
    _sig_legend(io)
end

function _show_fiegarch_header(io::IO, m::FIEGARCHModel{T}) where {T}
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    n_obs = length(m.y)
    left_spec = Pair[
        "Sample"       => "1 – $(n_obs)",
        "Observations" => n_obs,
        "Memory d"     => _fmt(m.d),
        "Truncation K" => m.truncation,
        "Converged"    => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, "FIEGARCH($(m.p),d,$(m.q)) Model  [MA(∞) truncation K=$(m.truncation)]",
                       left_spec, right_spec; banner_warning=banner)

    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 5 + m.q + m.p)
    end
    names = String["μ (mean)", "ω (intercept)", "θ (sign)", "γ (magnitude)"]
    vals = T[m.mu, m.omega, m.theta, m.gamma]
    for i in 1:m.q; push!(names, "φ[$i]"); push!(vals, m.phi[i]); end
    for j in 1:m.p; push!(names, "β[$j]"); push!(vals, m.beta[j]); end
    push!(names, "d (frac. int.)"); push!(vals, m.d)
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Parameter Estimates", names, vals, se; dist=:z, level=lv)
    _sig_legend(io)
end

# =============================================================================
# IGARCH / Component-GARCH / APARCH Model Types (EV-15, #423)
# =============================================================================

"""
    IGARCHModel{T} <: AbstractVolatilityModel

Integrated GARCH(p,q) (Engle & Bollerslev 1986) — a GARCH model with the
persistence constraint `Σαᵢ + Σβⱼ = 1` imposed **exactly**:

    σ²ₜ = ω + Σᵢ αᵢ ε²ₜ₋ᵢ + Σⱼ βⱼ σ²ₜ₋ⱼ ,   Σα + Σβ = 1

A shock to variance never dies out: `persistence(m) == 1`,
`unconditional_variance(m) == Inf`, and multi-step variance forecasts grow
linearly (the RiskMetrics EWMA is the special case `ω = 0`, IGARCH(1,1)). The
unit-sum constraint is enforced in optimization space via a multinomial-logit
simplex over the `q+p` ARCH/GARCH weights, so only `q+p-1` weight parameters are
free (`dof = 1 + q + p`: μ, ω, and `q+p-1` simplex logits).

# Fields
- `y,p,q,mu,omega,alpha,beta` — data, orders, mean, intercept and constrained
  ARCH/GARCH coefficients (`sum(alpha)+sum(beta) == 1`)
- `conditional_variance,standardized_residuals,residuals,fitted` — fitted series
- `loglik,aic,bic,method,converged,iterations`
- `param_vcov` — cached QMLE sandwich covariance in the free (`1+q+p`) transform space
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# References
- Engle & Bollerslev (1986). *Econometric Reviews* 5(1), 1–50.
"""
struct IGARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    alpha::Vector{T}
    beta::Vector{T}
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
    param_vcov::Matrix{T}
    dates::Union{Nothing,Vector{String}}
end

IGARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
               standardized_residuals, residuals, fitted, loglik, aic, bic,
               method, converged, iterations, param_vcov) where {T<:AbstractFloat} =
    IGARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
                   standardized_residuals, residuals, fitted, loglik, aic, bic,
                   method, converged, iterations, param_vcov, nothing)

function IGARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T,
                     alpha::Vector{T}, beta::Vector{T},
                     conditional_variance::Vector{T}, standardized_residuals::Vector{T},
                     residuals::Vector{T}, fitted::Vector{T},
                     loglik::T, aic::T, bic::T,
                     method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat}
    k = 1 + q + p
    IGARCHModel{T}(y, p, q, mu, omega, alpha, beta, conditional_variance,
                   standardized_residuals, residuals, fitted, loglik, aic, bic,
                   method, converged, iterations, fill(T(NaN), k, k), nothing)
end

"""
    CGARCHModel{T} <: AbstractVolatilityModel

Component GARCH(1,1) (Engle & Lee 1999) decomposing the conditional variance into
a slowly mean-reverting **permanent** (trend) component `qₜ` and a fast
**transitory** component `σ²ₜ − qₜ`:

    σ²ₜ = qₜ + α(ε²ₜ₋₁ − q_{t−1}) + β(σ²ₜ₋₁ − q_{t−1})
    qₜ  = ω + ρ(q_{t−1} − ω) + φ(ε²ₜ₋₁ − σ²ₜ₋₁)

The permanent component reverts to the long-run variance `ω` with persistence `ρ`
(typically `ρ → 1`); the transitory component has the faster persistence `α+β`.
Identification requires `ρ > α+β` (the trend must be more persistent than the
transitory cycle). `unconditional_variance(m) == ω` and `persistence(m) == ρ`.

# Fields
- `y,mu,omega,rho,phi,alpha,beta` — data, mean, long-run level, permanent
  persistence `ρ`, permanent shock loading `φ`, transitory ARCH/GARCH `α,β`
- `permanent` — permanent component `qₜ`; `transitory` — `σ²ₜ − qₜ`
- `conditional_variance,standardized_residuals,residuals,fitted`
- `loglik,aic,bic,method,converged,iterations`
- `param_vcov` — cached 6×6 QMLE sandwich covariance in transform space
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# References
- Engle & Lee (1999), in *Cointegration, Causality, and Forecasting* (Engle &
  White, eds.), Oxford University Press, 475–497.
"""
struct CGARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    mu::T
    omega::T
    rho::T
    phi::T
    alpha::T
    beta::T
    permanent::Vector{T}
    transitory::Vector{T}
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
    param_vcov::Matrix{T}
    dates::Union{Nothing,Vector{String}}
end

CGARCHModel{T}(y, mu, omega, rho, phi, alpha, beta, permanent, transitory,
               conditional_variance, standardized_residuals, residuals, fitted,
               loglik, aic, bic, method, converged, iterations,
               param_vcov) where {T<:AbstractFloat} =
    CGARCHModel{T}(y, mu, omega, rho, phi, alpha, beta, permanent, transitory,
                   conditional_variance, standardized_residuals, residuals, fitted,
                   loglik, aic, bic, method, converged, iterations, param_vcov, nothing)

function CGARCHModel(y::Vector{T}, mu::T, omega::T, rho::T, phi::T, alpha::T, beta::T,
                     permanent::Vector{T}, transitory::Vector{T},
                     conditional_variance::Vector{T}, standardized_residuals::Vector{T},
                     residuals::Vector{T}, fitted::Vector{T},
                     loglik::T, aic::T, bic::T,
                     method::Symbol, converged::Bool, iterations::Int) where {T<:AbstractFloat}
    CGARCHModel{T}(y, mu, omega, rho, phi, alpha, beta, permanent, transitory,
                   conditional_variance, standardized_residuals, residuals, fitted,
                   loglik, aic, bic, method, converged, iterations, fill(T(NaN), 6, 6), nothing)
end

"""
    APARCHModel{T} <: AbstractVolatilityModel

Asymmetric Power ARCH(p,q) (Ding, Granger & Engle 1993) modelling a free power `δ`
of the conditional standard deviation with a Box-Cox-style leverage term:

    σₜ^δ = ω + Σᵢ αᵢ(|εₜ₋ᵢ| − γᵢ εₜ₋ᵢ)^δ + Σⱼ βⱼ σₜ₋ⱼ^δ

with `δ > 0`, `γᵢ ∈ (−1, 1)` (leverage, `γ > 0` ⇒ negative shocks raise variance
more). APARCH nests the standard family exactly:
`(δ=2, γ=0)` ≡ GARCH; `(δ=2, γ free)` ≡ GJR-GARCH (reparameterized); `(δ=1, γ free)`
≡ Zakoïan's TARCH. Pin `δ` and/or `γ` via the `fix_delta` / `fix_gamma` keywords of
[`estimate_aparch`](@ref).

# Fields
- `y,p,q,mu,omega,alpha,gamma,beta,delta` — data, orders, mean, intercept, ARCH,
  leverage, GARCH, and power parameters
- `sigma_delta` — fitted `σₜ^δ` series; `conditional_variance` — `σ²ₜ = (σ^δ)^{2/δ}`
- `standardized_residuals,residuals,fitted`
- `loglik,aic,bic`
- `fixed_delta,fixed_gamma` — whether `δ`/`γ` were pinned (fewer free params)
- `n_params` — number of estimated (free) parameters
- `method,converged,iterations`
- `param_vcov` — cached QMLE sandwich covariance in the free transform space
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# References
- Ding, Granger & Engle (1993). *Journal of Empirical Finance* 1(1), 83–106.
"""
struct APARCHModel{T<:AbstractFloat} <: AbstractVolatilityModel
    y::Vector{T}
    p::Int
    q::Int
    mu::T
    omega::T
    alpha::Vector{T}
    gamma::Vector{T}
    beta::Vector{T}
    delta::T
    sigma_delta::Vector{T}
    conditional_variance::Vector{T}
    standardized_residuals::Vector{T}
    residuals::Vector{T}
    fitted::Vector{T}
    loglik::T
    aic::T
    bic::T
    fixed_delta::Bool
    fixed_gamma::Bool
    n_params::Int
    method::Symbol
    converged::Bool
    iterations::Int
    param_vcov::Matrix{T}
    dates::Union{Nothing,Vector{String}}
end

APARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, delta, sigma_delta,
               conditional_variance, standardized_residuals, residuals, fitted,
               loglik, aic, bic, fixed_delta, fixed_gamma, n_params,
               method, converged, iterations, param_vcov) where {T<:AbstractFloat} =
    APARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, delta, sigma_delta,
                   conditional_variance, standardized_residuals, residuals, fitted,
                   loglik, aic, bic, fixed_delta, fixed_gamma, n_params,
                   method, converged, iterations, param_vcov, nothing)

APARCHModel(y::Vector{T}, p::Int, q::Int, mu::T, omega::T, alpha::Vector{T},
            gamma::Vector{T}, beta::Vector{T}, delta::T, sigma_delta::Vector{T},
            conditional_variance::Vector{T}, standardized_residuals::Vector{T},
            residuals::Vector{T}, fitted::Vector{T}, loglik::T, aic::T, bic::T,
            fixed_delta::Bool, fixed_gamma::Bool, n_params::Int, method::Symbol,
            converged::Bool, iterations::Int,
            param_vcov::Matrix{T}) where {T<:AbstractFloat} =
    APARCHModel{T}(y, p, q, mu, omega, alpha, gamma, beta, delta, sigma_delta,
                   conditional_variance, standardized_residuals, residuals, fitted,
                   loglik, aic, bic, fixed_delta, fixed_gamma, n_params, method,
                   converged, iterations, param_vcov, nothing)

# -----------------------------------------------------------------------------
# Accessors
# -----------------------------------------------------------------------------

arch_order(m::IGARCHModel) = m.q
arch_order(m::APARCHModel) = m.q
arch_order(m::CGARCHModel) = 1
garch_order(m::IGARCHModel) = m.p
garch_order(m::APARCHModel) = m.p
garch_order(m::CGARCHModel) = 1

"""IGARCH persistence is unity by construction."""
persistence(m::IGARCHModel{T}) where {T} = one(T)
"""Permanent-component persistence `ρ` of a Component-GARCH model."""
persistence(m::CGARCHModel) = m.rho
"""
    persistence(m::APARCHModel)

Ding–Granger–Engle persistence `Σⱼ βⱼ + Σᵢ αᵢ E(|z|−γᵢz)^δ`, with the Gaussian
moment `E(|z|−γz)^δ` evaluated by the exact closed-form Gamma expression.
"""
function persistence(m::APARCHModel{T}) where {T}
    s = sum(m.beta)
    for i in 1:m.q
        s += m.alpha[i] * _aparch_kappa(m.gamma[i], m.delta)
    end
    T(s)
end

function halflife(m::Union{IGARCHModel, CGARCHModel, APARCHModel})
    p = persistence(m)
    (p <= zero(p) || p >= one(p)) && return Inf
    log(typeof(p)(0.5)) / log(p)
end

"""IGARCH is variance-nonstationary: the unconditional variance diverges."""
unconditional_variance(m::IGARCHModel{T}) where {T} = T(Inf)
"""Component-GARCH long-run variance equals the intercept `ω`."""
unconditional_variance(m::CGARCHModel) = m.omega
function unconditional_variance(m::APARCHModel{T}) where {T}
    p = persistence(m)
    p >= one(p) && return T(Inf)
    # m_s = E[σ_t^δ] = ω / (1 - persistence). When δ = 2, E[σ²] = m_s is exact.
    # For δ ≠ 2, apply Jensen correction E[(s_t)^{2/δ}] ≈ m_s^{2/δ}[1 + (1/δ)(2/δ - 1) CV²(s_t)],
    # which is exact for δ = 1 (TARCH) when the 2nd moment of σ_t exists.
    m_s = m.omega / (one(p) - p)
    if m.delta == T(2)
        return T(m_s)
    end
    cv2 = zero(T)
    if m.p == 1 && m.q == 1
        k1 = T(_aparch_kappa(m.gamma[1], m.delta))
        k2 = T(_aparch_kappa(m.gamma[1], T(2) * m.delta))
        sig_A2 = m.alpha[1]^2 * max(k2 - k1^2, zero(T))
        EA2 = p^2 + sig_A2
        if EA2 < one(T)
            cv2 = sig_A2 / (one(T) - EA2)
        elseif !isempty(m.sigma_delta)
            ms_emp = mean(m.sigma_delta)
            cv2 = var(m.sigma_delta; corrected=false) / max(ms_emp^2, eps(T))
        end
    elseif !isempty(m.sigma_delta)
        ms_emp = mean(m.sigma_delta)
        cv2 = var(m.sigma_delta; corrected=false) / max(ms_emp^2, eps(T))
    end
    jensen = max(one(T) + (one(T) / m.delta) * (T(2) / m.delta - one(T)) * cv2, T(0.1))
    return T(m_s^(T(2) / m.delta) * jensen)
end

"""
    component_variances(m::CGARCHModel) -> NamedTuple

Return the Engle–Lee permanent (`qₜ`, long-run trend), transitory (`σ²ₜ − qₜ`),
and total (`σ²ₜ`) conditional-variance series as a named tuple of vectors.

# Arguments
- `m::CGARCHModel`: Fitted component-GARCH model from [`estimate_cgarch`](@ref).

# Returns
- `(permanent, transitory, total)::NamedTuple`: Vectors of permanent, transitory, and total conditional variances.

# See Also
[`CGARCHModel`](@ref), [`estimate_cgarch`](@ref)
"""
component_variances(m::CGARCHModel) =
    (permanent=m.permanent, transitory=m.transitory, total=m.conditional_variance)

# -----------------------------------------------------------------------------
# StatsAPI
# -----------------------------------------------------------------------------

StatsAPI.nobs(m::IGARCHModel) = length(m.y)
StatsAPI.nobs(m::CGARCHModel) = length(m.y)
StatsAPI.nobs(m::APARCHModel) = length(m.y)

"""Coefficient vector `[μ, ω, α₁…αq, β₁…βp]` (with `Σα+Σβ = 1`)."""
StatsAPI.coef(m::IGARCHModel) = vcat(m.mu, m.omega, m.alpha, m.beta)
"""Coefficient vector `[μ, ω, ρ, φ, α, β]`."""
StatsAPI.coef(m::CGARCHModel) = [m.mu, m.omega, m.rho, m.phi, m.alpha, m.beta]
"""Coefficient vector `[μ, ω, α₁…αq, γ₁…γq, β₁…βp, δ]`."""
StatsAPI.coef(m::APARCHModel) = vcat(m.mu, m.omega, m.alpha, m.gamma, m.beta, m.delta)

StatsAPI.residuals(m::IGARCHModel) = m.residuals
StatsAPI.residuals(m::CGARCHModel) = m.residuals
StatsAPI.residuals(m::APARCHModel) = m.residuals
StatsAPI.predict(m::IGARCHModel) = m.conditional_variance
StatsAPI.predict(m::CGARCHModel) = m.conditional_variance
StatsAPI.predict(m::APARCHModel) = m.conditional_variance
StatsAPI.loglikelihood(m::IGARCHModel) = m.loglik
StatsAPI.loglikelihood(m::CGARCHModel) = m.loglik
StatsAPI.loglikelihood(m::APARCHModel) = m.loglik
StatsAPI.aic(m::IGARCHModel) = m.aic
StatsAPI.aic(m::CGARCHModel) = m.aic
StatsAPI.aic(m::APARCHModel) = m.aic
StatsAPI.bic(m::IGARCHModel) = m.bic
StatsAPI.bic(m::CGARCHModel) = m.bic
StatsAPI.bic(m::APARCHModel) = m.bic

"""Number of estimated parameters: `1 + q + p` (μ, ω, `q+p-1` simplex weights)."""
StatsAPI.dof(m::IGARCHModel) = 1 + m.q + m.p
"""Number of estimated parameters: 6 `[μ, ω, ρ, φ, α, β]`."""
StatsAPI.dof(::CGARCHModel) = 6
"""Number of estimated (free) parameters — depends on `fix_delta`/`fix_gamma`."""
StatsAPI.dof(m::APARCHModel) = m.n_params

StatsAPI.islinear(::IGARCHModel) = false
StatsAPI.islinear(::CGARCHModel) = false
StatsAPI.islinear(::APARCHModel) = false
StatsAPI.dof_residual(m::IGARCHModel) = length(m.residuals) - dof(m)
StatsAPI.dof_residual(m::CGARCHModel) = length(m.residuals) - dof(m)
StatsAPI.dof_residual(m::APARCHModel) = length(m.residuals) - dof(m)

# -----------------------------------------------------------------------------
# Display
# -----------------------------------------------------------------------------

Base.show(io::IO, m::IGARCHModel) =
    _show_volatility_model(io, "IGARCH($(m.p),$(m.q)) Model", m; alpha=m.alpha, beta=m.beta)

Base.show(io::IO, m::CGARCHModel) = _show_cgarch(io, m)
Base.show(io::IO, m::APARCHModel) = _show_aparch(io, m)

function _show_cgarch(io::IO, m::CGARCHModel{T}) where {T}
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    n_obs = length(m.y)
    left_spec = Pair[
        "Sample"                => "1 – $(n_obs)",
        "Observations"          => n_obs,
        "Perm. persistence ρ"   => _fmt(m.rho),
        "Transitory α+β"        => _fmt(m.alpha + m.beta),
        "Unconditional σ²"      => _fmt(m.omega),
        "Converged"             => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, "Component-GARCH(1,1) Model", left_spec, right_spec;
                       banner_warning=banner)

    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 6)
    end
    names = String["μ (mean)", "ω (long-run σ²)", "ρ (perm. persist.)",
                   "φ (perm. loading)", "α (transitory)", "β (transitory)"]
    vals = T[m.mu, m.omega, m.rho, m.phi, m.alpha, m.beta]
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Parameter Estimates", names, vals, se; dist=:z, level=lv)
    _sig_legend(io)
end

function _show_aparch(io::IO, m::APARCHModel{T}) where {T}
    tag = m.fixed_delta || m.fixed_gamma ?
        "  [" * (m.fixed_delta ? "δ=$(_fmt(m.delta; digits=4)) fixed" : "") *
        (m.fixed_delta && m.fixed_gamma ? ", " : "") *
        (m.fixed_gamma ? "γ fixed" : "") * "]" : ""
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    n_obs = length(m.y)
    pers = persistence(m)
    uv = unconditional_variance(m)
    left_spec = Pair[
        "Sample"           => "1 – $(n_obs)",
        "Observations"     => n_obs,
        "Power δ"          => (m.fixed_delta ? "$(_fmt(m.delta)) (fixed)" : _fmt(m.delta)),
        "Persistence"      => _fmt(pers),
        "Unconditional σ²" => (isfinite(uv) ? _fmt(uv) : "∞"),
        "Converged"        => _yesno(m.converged),
    ]
    if m.fixed_gamma && !isempty(m.gamma)
        insert!(left_spec, 4, "Leverage γ" => "$(_fmt(m.gamma[1])) (fixed)")
    end
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, "APARCH($(m.p),$(m.q)) Model" * tag, left_spec, right_spec;
                       banner_warning=banner)

    se = try
        stderror(m)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        fill(T(NaN), 3 + 2m.q + m.p)
    end
    names = String["μ (mean)", "ω (intercept)"]
    vals = T[m.mu, m.omega]
    se_disp = T[se[1], se[2]]
    idx = 3
    for i in 1:m.q
        push!(names, "α[$i]"); push!(vals, m.alpha[i]); push!(se_disp, se[idx])
        idx += 1
    end
    for i in 1:m.q
        if !m.fixed_gamma
            push!(names, "γ[$i]"); push!(vals, m.gamma[i]); push!(se_disp, se[idx])
        end
        idx += 1
    end
    for j in 1:m.p
        push!(names, "β[$j]"); push!(vals, m.beta[j]); push!(se_disp, se[idx])
        idx += 1
    end
    if !m.fixed_delta
        push!(names, "δ (power)"); push!(vals, m.delta); push!(se_disp, se[idx])
    end
    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))
    _coef_table(io, "Parameter Estimates", names, vals, se_disp; dist=:z, level=lv)
    _sig_legend(io)
end

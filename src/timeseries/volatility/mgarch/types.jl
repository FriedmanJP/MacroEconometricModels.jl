# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions, accessors, StatsAPI interface, and display for multivariate GARCH
models — CCC (Bollerslev 1990), DCC/cDCC (Engle 2002 / Aielli 2013), and scalar/diagonal
BEKK(1,1) (Engle & Kroner 1995). EV-16 (#424).
"""

# =============================================================================
# MGARCHModel container
# =============================================================================

"""
    MGARCHModel{T} <: AbstractMGARCHModel

Fitted multivariate GARCH model producing a path of conditional covariance matrices
`Hₜ` (n×n) for a T×n return series.

# Fields
- `Y::Matrix{T}`: Data (T×n).
- `mu::Vector{T}`: Estimated per-series mean (length n).
- `margins::Vector{GARCHModel{T}}`: Univariate GARCH margin fits (empty for BEKK, which
  models the covariance directly).
- `H::Array{T,3}`: Conditional covariance matrices, `H[:,:,t]` is n×n (length-T path).
- `R::Union{Matrix{T},Array{T,3}}`: Conditional correlations — a constant `Matrix{T}`
  for CCC, a time-varying `Array{T,3}` (`R[:,:,t]`) for DCC and BEKK.
- `Rbar::Matrix{T}`: Unconditional / targeting correlation matrix.
- `params::Vector{T}`: Second-stage parameters (`[a,b]` for DCC / scalar BEKK,
  `[a₁…aₙ,b₁…bₙ]` for diagonal BEKK; empty for CCC).
- `param_names::Vector{String}`: Labels aligned with `params`.
- `param_vcov::Matrix{T}`: Cached QML sandwich covariance of `params` (second stage).
- `loglik::T`: Maximized joint Gaussian (quasi) log-likelihood.
- `aic::T`, `bic::T`: Information criteria (total parameter count = Σ margin dof + stage-2).
- `kind::Symbol`: `:ccc`, `:dcc`, or `:bekk`.
- `correction::Symbol`: DCC targeting correction — `:none` (standard) or `:aielli` (cDCC).
- `bekk_kind::Symbol`: `:scalar` or `:diagonal` (only meaningful when `kind == :bekk`).
- `converged::Bool`: Whether the second-stage optimizer converged.
- `n::Int`: Number of series.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct MGARCHModel{T<:AbstractFloat} <: AbstractMGARCHModel
    Y::Matrix{T}
    mu::Vector{T}
    margins::Vector{GARCHModel{T}}
    H::Array{T,3}
    R::Union{Matrix{T},Array{T,3}}
    Rbar::Matrix{T}
    params::Vector{T}
    param_names::Vector{String}
    param_vcov::Matrix{T}
    loglik::T
    aic::T
    bic::T
    kind::Symbol
    correction::Symbol
    bekk_kind::Symbol
    converged::Bool
    n::Int
    dates::Union{Nothing,Vector{String}}
end

MGARCHModel{T}(Y, mu, margins, H, R, Rbar, params, param_names, param_vcov,
               loglik, aic, bic, kind, correction, bekk_kind, converged, n) where {T<:AbstractFloat} =
    MGARCHModel{T}(Y, mu, margins, H, R, Rbar, params, param_names, param_vcov,
                   loglik, aic, bic, kind, correction, bekk_kind, converged, n, nothing)

"""
    MGARCHForecast{T<:AbstractFloat} <: AbstractForecastResult{T}

Out-of-sample `h`-step-ahead conditional covariance forecast returned by
`forecast(m::MGARCHModel, h)`.

# Fields
- `covariance::Array{T,3}`: `n × n × h` array of predicted conditional covariance matrices
- `horizon::Int`: forecast horizon `h`
- `kind::Symbol`: model kind (`:ccc`, `:dcc`, or `:bekk`)
- `n::Int`: number of series
- `dates::Union{Nothing,Vector{String}}`: optional historical observation date labels
"""
struct MGARCHForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    covariance::Array{T,3}
    horizon::Int
    kind::Symbol
    n::Int
    dates::Union{Nothing,Vector{String}}
end

MGARCHForecast{T}(covariance, horizon, kind, n) where {T<:AbstractFloat} =
    MGARCHForecast{T}(covariance, horizon, kind, n, nothing)

point_forecast(fc::MGARCHForecast) = fc.covariance
point_estimate(fc::MGARCHForecast) = fc.covariance
has_uncertainty(::MGARCHForecast) = false
uncertainty_bounds(::MGARCHForecast) = nothing
lower_bound(::MGARCHForecast) = nothing
upper_bound(::MGARCHForecast) = nothing

function Base.show(io::IO, fc::MGARCHForecast{T}) where {T}
    if get(io, :compact, false)
        print(io, "MGARCHForecast{$T}(kind=:$(fc.kind), n=$(fc.n), horizon=$(fc.horizon))")
        return nothing
    end
    data = Matrix{Any}(undef, fc.horizon, fc.n + 1)
    for k in 1:fc.horizon
        data[k, 1] = k
        for i in 1:fc.n
            data[k, i + 1] = _fmt(fc.covariance[i, i, k])
        end
    end
    _pretty_table(io, data;
        title = "MGARCH ($(uppercase(string(fc.kind)))) Variance Forecasts (h=$(fc.horizon))",
        column_labels = vcat("Horizon", ["Var[$i]" for i in 1:fc.n]),
        alignment = fill(:r, fc.n + 1))
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", fc::MGARCHForecast) = show(io, fc)
report(fc::MGARCHForecast) = show(stdout, fc)
report(io::IO, fc::MGARCHForecast) = show(io, fc)

# =============================================================================
# Accessors
# =============================================================================

"""
    covariances(m::MGARCHModel) -> Array{T,3}

Return the estimated conditional covariance path ``H_t`` as an `n × n × T` array,
where `covariances(m)[:, :, t]` is the symmetric positive-semidefinite covariance
matrix at period `t`.

# Arguments
- `m::MGARCHModel`: Fitted multivariate GARCH model (`:ccc`, `:dcc`, or `:bekk`).

# Returns
- `Array{T,3}`: `n × n × T` conditional covariance trajectory.

# See Also
[`correlations`](@ref), [`variances`](@ref), [`MGARCHModel`](@ref)
"""
covariances(m::MGARCHModel) = m.H

"""
    correlations(m::MGARCHModel) -> Array{T,3}

Return the estimated conditional correlation path ``R_t`` as an `n × n × T` array.
For DCC and BEKK, returns the time-varying correlation matrices ``R_{ij,t} = H_{ij,t} / \\sqrt{H_{ii,t} H_{jj,t}}``.
For CCC, broadcasts the constant correlation matrix across all `T` periods.

# Arguments
- `m::MGARCHModel`: Fitted multivariate GARCH model (`:ccc`, `:dcc`, or `:bekk`).

# Returns
- `Array{T,3}`: `n × n × T` conditional correlation trajectory.

# See Also
[`covariances`](@ref), [`variances`](@ref), [`MGARCHModel`](@ref)
"""
function correlations(m::MGARCHModel{T}) where {T}
    Tn = size(m.H, 3)
    if m.R isa Array{T,3}
        return m.R
    elseif m.kind === :bekk
        out = Array{T,3}(undef, m.n, m.n, Tn)
        @inbounds for t in 1:Tn
            out[:, :, t] .= _corr_from_cov(@view m.H[:, :, t])
        end
        return out
    else
        Rc = m.R::Matrix{T}
        out = Array{T,3}(undef, m.n, m.n, Tn)
        @inbounds for t in 1:Tn
            out[:, :, t] .= Rc
        end
        return out
    end
end

"""
    variances(m::MGARCHModel) -> Matrix{T}

Return the conditional variance trajectories as a `T × n` matrix, where column `i`
extracts the diagonal `H_t[i, i]` for series `i` across time.

# Arguments
- `m::MGARCHModel`: Fitted multivariate GARCH model (`:ccc`, `:dcc`, or `:bekk`).

# Returns
- `Matrix{T}`: `T × n` matrix of univariate conditional variances.

# See Also
[`covariances`](@ref), [`correlations`](@ref), [`MGARCHModel`](@ref)
"""
function variances(m::MGARCHModel{T}) where {T}
    Tn = size(m.H, 3)
    out = Matrix{T}(undef, Tn, m.n)
    @inbounds for t in 1:Tn, i in 1:m.n
        out[t, i] = m.H[i, i, t]
    end
    out
end

# =============================================================================
# StatsAPI interface
# =============================================================================

"""Number of time-series observations (rows of `Y`)."""
StatsAPI.nobs(m::MGARCHModel) = size(m.Y, 1)
"""Second-stage parameter vector (`[a,b]` for DCC/scalar BEKK; empty for CCC)."""
StatsAPI.coef(m::MGARCHModel) = m.params
"""Estimated conditional covariance path `Hₜ` (n×n×T)."""
StatsAPI.predict(m::MGARCHModel) = m.H
"""Maximized joint (quasi) log-likelihood."""
StatsAPI.loglikelihood(m::MGARCHModel) = m.loglik
"""Akaike Information Criterion."""
StatsAPI.aic(m::MGARCHModel) = m.aic
"""Bayesian Information Criterion."""
StatsAPI.bic(m::MGARCHModel) = m.bic
"""Total number of estimated parameters (margins + targeted correlations/covariances + second-stage params)."""
function StatsAPI.dof(m::MGARCHModel)
    if m.kind === :ccc
        return sum(StatsAPI.dof(g) for g in m.margins) + m.n * (m.n - 1) ÷ 2
    elseif m.kind === :dcc
        return sum(StatsAPI.dof(g) for g in m.margins) + m.n * (m.n - 1) ÷ 2 + length(m.params)
    else # :bekk
        return length(m.mu) + m.n * (m.n + 1) ÷ 2 + length(m.params)
    end
end
"""`false` — multivariate GARCH is a nonlinear model."""
StatsAPI.islinear(::MGARCHModel) = false

"""Second-stage QML sandwich variance-covariance matrix for `params` (0×0 for CCC)."""
function StatsAPI.vcov(m::MGARCHModel{T}) where {T}
    isempty(m.params) && return Matrix{T}(undef, 0, 0)
    return Matrix{T}(m.param_vcov)
end

"""
    StatsAPI.stderror(m::MGARCHModel) -> Vector{T}

Second-stage QML sandwich standard errors for `params` (`[a,b]` etc.). Empty for CCC.
Margin standard errors are available via `stderror(m.margins[i])`.
"""
function StatsAPI.stderror(m::MGARCHModel{T}) where {T}
    isempty(m.params) && return T[]
    V = m.param_vcov
    (size(V, 1) == length(m.params) && all(isfinite, V)) || return fill(T(NaN), length(m.params))
    return _vol_diag_se(V)
end

"""Wald confidence intervals for second-stage MGARCH parameters (`0 × 2` for CCC)."""
function StatsAPI.confint(m::MGARCHModel{T}; level::Real=DEFAULT_CI_MACRO) where {T}
    lv = _validate_conf_level(level)
    isempty(m.params) && return Matrix{T}(undef, 0, 2)
    se = stderror(m)
    z = T(_conf_z(lv))
    return hcat(m.params .- z .* se, m.params .+ z .* se)
end

# =============================================================================
# Display
# =============================================================================

Base.show(io::IO, m::MGARCHModel) = _show_mgarch(io, m)

function _show_mgarch(io::IO, m::MGARCHModel{T}) where {T}
    kindlabel = m.kind === :ccc ? "CCC (Bollerslev 1990)" :
                m.kind === :dcc ? (m.correction === :aielli ? "cDCC (Aielli 2013)" : "DCC (Engle 2002)") :
                "BEKK-$(m.bekk_kind) (Engle-Kroner 1995)"
    n_obs = size(m.Y, 1)
    banner = m.converged ? nothing :
        "Warning: Optimization did not converge; parameter estimates may not reflect the optimum."
    left_spec = Pair[
        "Series"       => m.n,
        "Sample"       => "1 – $(n_obs)",
        "Observations" => n_obs,
        "Model"        => string(m.kind),
        "Converged"    => _yesno(m.converged),
    ]
    right_spec = Pair[
        "Log-likelihood" => _fmt(m.loglik; digits=4),
        "AIC"            => _fmt(m.aic; digits=4),
        "BIC"            => _fmt(m.bic; digits=4),
    ]
    _estimation_header(io, "Multivariate GARCH — $(kindlabel)", left_spec, right_spec;
                       banner_warning=banner)

    lv = _validate_conf_level(get(io, :conf_level, default_ci_level(m)))

    # Margin summaries (CCC/DCC)
    if !isempty(m.margins)
        mnames = String[]
        mvals = T[]
        mse = T[]
        p1, q1 = m.margins[1].p, m.margins[1].q
        for (i, g) in enumerate(m.margins)
            gse = try
                stderror(g)
            catch _err
                (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
                fill(T(NaN), 2 + g.q + g.p)
            end
            push!(mnames, "series $i: α₁"); push!(mvals, g.alpha[1]); push!(mse, gse[3])
            if g.p >= 1
                push!(mnames, "series $i: β₁"); push!(mvals, g.beta[1]); push!(mse, gse[3 + g.q])
            end
        end
        _coef_table(io, "Margin GARCH($p1,$q1) persistence", mnames, mvals, mse;
                    dist=:z, level=lv)
    end

    # Second-stage block
    if !isempty(m.params)
        se = try
            stderror(m)
        catch _err
            (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
            fill(T(NaN), length(m.params))
        end
        _coef_table(io, "Dynamics", m.param_names, m.params, se;
                    dist=:z, level=lv)
    end

    isempty(m.params) || _sig_legend(io)
end

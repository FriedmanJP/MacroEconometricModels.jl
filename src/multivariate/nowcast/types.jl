# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Nowcasting model types — DFM, Large BVAR, Bridge Equations.

Based on the ECB Nowcasting Toolbox (Linzenich & Meunier 2024, WP 3004).
"""

# =============================================================================
# DFM Nowcasting Result
# =============================================================================

"""
    NowcastDFM{T<:AbstractFloat} <: AbstractNowcastModel

Dynamic factor model nowcasting result (Bańbura & Modugno 2014).

Estimates factors from mixed-frequency data with arbitrary missing patterns
using EM algorithm + Kalman smoother.

# Fields
- `X_sm::Matrix{T}` — smoothed data (NaN filled)
- `F::Matrix{T}` — smoothed factors (T_obs × state_dim)
- `C::Matrix{T}` — observation loadings
- `A::Matrix{T}` — state transition matrix
- `Q::Matrix{T}` — state innovation covariance
- `R::Matrix{T}` — observation noise covariance (diagonal)
- `Mx::Vector{T}` — data column means (for standardization)
- `Wx::Vector{T}` — data column stds
- `Z_0::Vector{T}` — initial state mean
- `V_0::Matrix{T}` — initial state covariance
- `r::Int` — number of factors
- `p::Int` — VAR lags in factor dynamics
- `blocks::Matrix{Int}` — block structure (N × n_blocks)
- `loglik::T` — log-likelihood at convergence
- `n_iter::Int` — EM iterations used
- `nM::Int` — number of monthly variables
- `nQ::Int` — number of quarterly variables
- `idio::Symbol` — idiosyncratic spec (:ar1 or :iid)
- `data::Matrix{T}` — original data with NaN (the vintage `nowcast_news` needs)
- `converged::Bool` — whether EM log-likelihood converged
- `iterations::Int` — EM iterations run
- `dates::Union{Nothing,Vector{String}}` — optional observation date labels

`X_sm` and `data` both store the panel, so a serialized `NowcastDFM` duplicates it
on disk; enable compression when persisting large vintages.
- `varnames`: optional variable display names overriding default column labels.
"""
struct NowcastDFM{T<:AbstractFloat} <: AbstractNowcastModel
    X_sm::Matrix{T}
    F::Matrix{T}
    C::Matrix{T}
    A::Matrix{T}
    Q::Matrix{T}
    R::Matrix{T}
    Mx::Vector{T}
    Wx::Vector{T}
    Z_0::Vector{T}
    V_0::Matrix{T}
    r::Int
    p::Int
    blocks::Matrix{Int}
    loglik::T
    n_iter::Int
    nM::Int
    nQ::Int
    idio::Symbol
    data::Matrix{T}
    converged::Bool
    iterations::Int
    dates::Union{Nothing,Vector{String}}
    varnames::Union{Nothing,Vector{String}}
end

NowcastDFM{T}(X_sm, F, C, A, Q, R, Mx, Wx, Z_0, V_0, r, p, blocks, loglik,
              n_iter, nM, nQ, idio, data, converged, iterations,
              dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastDFM{T}(X_sm, F, C, A, Q, R, Mx, Wx, Z_0, V_0, r, p, blocks, loglik,
                  n_iter, nM, nQ, idio, data, converged, iterations, dates, nothing)

NowcastDFM(X_sm::Matrix{T}, F::Matrix{T}, C::Matrix{T}, A::Matrix{T}, Q::Matrix{T},
           R::Matrix{T}, Mx::Vector{T}, Wx::Vector{T}, Z_0::Vector{T}, V_0::Matrix{T},
           r::Int, p::Int, blocks::Matrix{Int}, loglik::T, n_iter::Int, nM::Int,
           nQ::Int, idio::Symbol, data::Matrix{T}, converged::Bool, iterations::Int,
           dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastDFM{T}(X_sm, F, C, A, Q, R, Mx, Wx, Z_0, V_0, r, p, blocks, loglik,
                  n_iter, nM, nQ, idio, data, converged, iterations, dates, nothing)

# =============================================================================
# Large BVAR Nowcasting Result
# =============================================================================

"""
    NowcastBVAR{T<:AbstractFloat} <: AbstractNowcastModel

Large Bayesian VAR nowcasting result (Cimadomo et al. 2022).

Two priors are available, selected by `prior`:

- `:conjugate` (default) — the GLP Normal-Inverse-Wishart dummy-observation prior. `Σ` is
  integrated out; the posterior mode is one stacked least-squares solve.
- `:litterman` — Litterman's (1986) non-conjugate prior with `Σ` fixed and diagonal. The
  equations separate, which is what makes `theta_cross` possible: under the conjugate prior
  `Var(vec(B)) = Σ ⊗ (X_d'X_d)^{-1}`, so the own-versus-cross prior variance ratio for a
  given regressor is `Σ_mm/Σ_jj` whatever the dummy rows are, and no cross-variable
  tightness parameter can exist.

# Fields
- `X_sm::Matrix{T}` — smoothed data (NaN filled)
- `beta::Matrix{T}` — posterior mode VAR coefficients
- `sigma::Matrix{T}` — error covariance (posterior mode under `:conjugate`; the fixed
  `diag(σ̂²)` under `:litterman`)
- `lambda::T` — overall shrinkage
- `theta::T` — Minnesota lag-decay exponent (Litterman `d` / GLP `α`)
- `miu::T` — sum-of-coefficients prior weight
- `alpha::T` — co-persistence prior weight
- `theta_cross::T` — cross-variable relative tightness; `< 1` shrinks other variables' lags
  harder than own lags. `NaN` under `:conjugate`, where it is not a free parameter.
- `prior::Symbol` — `:conjugate` or `:litterman`
- `lags::Int` — number of lags
- `loglik::T` — log marginal likelihood **of the prior actually used**; the conjugate NIW
  and the fixed-`Σ` Litterman criteria are different objectives and are NOT comparable
  across `prior` settings
- `nM::Int` — number of monthly variables
- `nQ::Int` — number of quarterly variables
- `data::Matrix{T}` — original data with NaN
- `converged::Bool` — whether hyperparameter optimization reached an interior optimum
- `dates::Union{Nothing,Vector{String}}` — optional observation date labels
- `varnames`: optional variable display names overriding default column labels.
"""
struct NowcastBVAR{T<:AbstractFloat} <: AbstractNowcastModel
    X_sm::Matrix{T}
    beta::Matrix{T}
    sigma::Matrix{T}
    lambda::T
    theta::T
    miu::T
    alpha::T
    lags::Int
    loglik::T
    nM::Int
    nQ::Int
    data::Matrix{T}
    converged::Bool   # GLP hyperparameter optimizer reached an interior optimum (not the box edge)
    theta_cross::T
    prior::Symbol
    dates::Union{Nothing,Vector{String}}
    varnames::Union{Nothing,Vector{String}}
end

NowcastBVAR{T}(X_sm, beta, sigma, lambda, theta, miu, alpha, lags, loglik,
               nM, nQ, data, converged, theta_cross, prior,
               dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastBVAR{T}(X_sm, beta, sigma, lambda, theta, miu, alpha, lags, loglik,
                   nM, nQ, data, converged, theta_cross, prior, dates, nothing)

NowcastBVAR(X_sm::Matrix{T}, beta::Matrix{T}, sigma::Matrix{T}, lambda::T, theta::T,
            miu::T, alpha::T, lags::Int, loglik::T, nM::Int, nQ::Int, data::Matrix{T},
            converged::Bool, theta_cross::T, prior::Symbol,
            dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastBVAR{T}(X_sm, beta, sigma, lambda, theta, miu, alpha, lags, loglik,
                   nM, nQ, data, converged, theta_cross, prior, dates, nothing)

# =============================================================================
# Bridge Equation Nowcasting Result
# =============================================================================

"""
    NowcastBridge{T<:AbstractFloat} <: AbstractNowcastModel

Bridge equation combination nowcasting result (Bańbura et al. 2023).

Combines multiple OLS bridge regressions (each using a pair of monthly
indicators) via median combination.

# Fields
- `X_sm::Matrix{T}` — smoothed data (NaN filled by interpolation)
- `Y_nowcast::Vector{T}` — combined nowcast for target variable (per quarter)
- `Y_individual::Matrix{T}` — individual equation nowcasts (n_quarters × n_equations)
- `n_equations::Int` — number of bridge equations
- `coefficients::Vector{Vector{T}}` — OLS coefficients per equation
- `nM::Int` — number of monthly variables
- `nQ::Int` — number of quarterly variables
- `lagM::Int` — monthly indicator lags
- `lagQ::Int` — quarterly indicator lags
- `lagY::Int` — autoregressive lags
- `data::Matrix{T}` — original data with NaN
- `dates::Union{Nothing,Vector{String}}` — optional observation date labels
- `varnames`: optional variable display names overriding default column labels.
"""
struct NowcastBridge{T<:AbstractFloat} <: AbstractNowcastModel
    X_sm::Matrix{T}
    Y_nowcast::Vector{T}
    Y_individual::Matrix{T}
    n_equations::Int
    coefficients::Vector{Vector{T}}
    nM::Int
    nQ::Int
    lagM::Int
    lagQ::Int
    lagY::Int
    data::Matrix{T}
    dates::Union{Nothing,Vector{String}}
    varnames::Union{Nothing,Vector{String}}
end

NowcastBridge{T}(X_sm, Y_nowcast, Y_individual, n_equations, coefficients,
                 nM, nQ, lagM, lagQ, lagY, data,
                 dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastBridge{T}(X_sm, Y_nowcast, Y_individual, n_equations, coefficients,
                     nM, nQ, lagM, lagQ, lagY, data, dates, nothing)

NowcastBridge(X_sm::Matrix{T}, Y_nowcast::Vector{T}, Y_individual::Matrix{T},
              n_equations::Int, coefficients::Vector{Vector{T}},
              nM::Int, nQ::Int, lagM::Int, lagQ::Int, lagY::Int, data::Matrix{T},
              dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastBridge{T}(X_sm, Y_nowcast, Y_individual, n_equations, coefficients,
                     nM, nQ, lagM, lagQ, lagY, data, dates, nothing)

# =============================================================================
# Unified Nowcast Result
# =============================================================================

"""
    NowcastResult{T<:AbstractFloat}

Unified nowcast result wrapping any `AbstractNowcastModel`.

# Fields
- `model::AbstractNowcastModel` — underlying model
- `X_sm::Matrix{T}` — smoothed/nowcasted data
- `target_index::Int` — column index of target variable
- `nowcast::T` — current-quarter nowcast value
- `forecast::T` — next-quarter forecast value
- `method::Symbol` — `:dfm`, `:bvar`, or `:bridge`
- `dates::Union{Nothing,Vector{String}}` — optional observation date labels
"""
struct NowcastResult{T<:AbstractFloat}
    model::AbstractNowcastModel
    X_sm::Matrix{T}
    target_index::Int
    nowcast::T
    forecast::T
    method::Symbol
    dates::Union{Nothing,Vector{String}}
end

NowcastResult{T}(model, X_sm, target_index, nowcast, forecast, method) where {T<:AbstractFloat} =
    NowcastResult{T}(model, X_sm, target_index, nowcast, forecast, method, nothing)

NowcastResult(model::AbstractNowcastModel, X_sm::Matrix{T}, target_index::Int,
              nowcast::T, forecast::T, method::Symbol) where {T<:AbstractFloat} =
    NowcastResult{T}(model, X_sm, target_index, nowcast, forecast, method, nothing)

# =============================================================================
# News Decomposition Result
# =============================================================================

"""
    NowcastNews{T<:AbstractFloat}

News decomposition result (Bańbura & Modugno 2014).

Decomposes nowcast revision into contributions from new data releases (news),
data revisions, and parameter re-estimation.

# Fields
- `old_nowcast::T` — previous nowcast value
- `new_nowcast::T` — updated nowcast value
- `impact_news::Vector{T}` — per-release news impact
- `impact_revision::T` — data revision impact
- `impact_reestimation::T` — parameter re-estimation impact (residual)
- `group_impacts::Vector{T}` — news aggregated by variable group
- `group_names::Vector{String}` — labels for each group in group_impacts
- `variable_names::Vector{String}` — names for each news release
"""
struct NowcastNews{T<:AbstractFloat}
    old_nowcast::T
    new_nowcast::T
    impact_news::Vector{T}
    impact_revision::T
    impact_reestimation::T
    group_impacts::Vector{T}
    group_names::Vector{String}
    variable_names::Vector{String}
end

# =============================================================================
# StatsAPI interface for nowcast types
# =============================================================================

StatsAPI.loglikelihood(m::NowcastDFM) = m.loglik
StatsAPI.loglikelihood(m::NowcastBVAR) = m.loglik

StatsAPI.predict(m::NowcastDFM) = m.X_sm
StatsAPI.predict(m::NowcastBVAR) = m.X_sm
StatsAPI.predict(m::NowcastBridge) = m.X_sm

StatsAPI.nobs(m::NowcastDFM) = size(m.data, 1)
StatsAPI.nobs(m::NowcastBVAR) = size(m.data, 1)
StatsAPI.nobs(m::NowcastBridge) = size(m.data, 1)

# =============================================================================
# NowcastForecast — display wrapper for forecast() output (S3/T167)
# =============================================================================

"""
    NowcastForecast{T} <: AbstractForecastResult{T}

Display wrapper for nowcast multi-step forecast output supporting `show`/`report`
while forwarding `size`, `length`, `getindex`, and `iterate` to `values`.

# Fields
- `values::Union{Vector{T},Matrix{T}}`: Forecast values (length-`h` `Vector` when `target_var !== nothing`, else `h × N` `Matrix`).
- `h::Int`: Number of forecast horizons.
- `target_var::Union{Int,Nothing}`: Target variable column index when forecasting a single series, else `nothing`.
- `varnames::Union{Vector{String},Nothing}`: Optional variable names for multi-series display.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
- `frequency`: observation `Frequency` enum (`Monthly`, `Quarterly`, `Yearly`, `Daily`, `Weekly`, `SemiAnnual`, or `Other`).
"""
struct NowcastForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    values::Union{Vector{T},Matrix{T}}
    h::Int
    target_var::Union{Int,Nothing}
    varnames::Union{Vector{String},Nothing}
    dates::Union{Nothing,Vector{String}}
    frequency::Frequency
end

NowcastForecast{T}(values, h, target_var, varnames) where {T<:AbstractFloat} =
    NowcastForecast{T}(values, h, target_var, varnames, nothing, Other)
NowcastForecast{T}(values, h, target_var, varnames,
                   dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastForecast{T}(values, h, target_var, varnames, dates, Other)
NowcastForecast(values::Vector{T}, h::Int, target_var::Union{Int,Nothing},
                varnames::Union{Vector{String},Nothing}) where {T<:AbstractFloat} =
    NowcastForecast{T}(values, h, target_var, varnames, nothing, Other)
NowcastForecast(values::Matrix{T}, h::Int, target_var::Union{Int,Nothing},
                varnames::Union{Vector{String},Nothing}) where {T<:AbstractFloat} =
    NowcastForecast{T}(values, h, target_var, varnames, nothing, Other)
NowcastForecast(values::Vector{T}, h::Int, target_var::Union{Int,Nothing},
                varnames::Union{Vector{String},Nothing},
                dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastForecast{T}(values, h, target_var, varnames, dates, Other)
NowcastForecast(values::Matrix{T}, h::Int, target_var::Union{Int,Nothing},
                varnames::Union{Vector{String},Nothing},
                dates::Union{Nothing,Vector{String}}) where {T<:AbstractFloat} =
    NowcastForecast{T}(values, h, target_var, varnames, dates, Other)

point_forecast(f::NowcastForecast) = f.values
lower_bound(::NowcastForecast) = nothing
upper_bound(::NowcastForecast) = nothing
forecast_horizon(f::NowcastForecast) = f.h

Base.size(f::NowcastForecast) = size(f.values)
Base.size(f::NowcastForecast, d::Integer) = size(f.values, d)
Base.length(f::NowcastForecast) = length(f.values)
Base.getindex(f::NowcastForecast, i...) = getindex(f.values, i...)
Base.iterate(f::NowcastForecast, state...) = iterate(f.values, state...)
Base.eltype(::Type{NowcastForecast{T}}) where {T} = T

function Base.show(io::IO, f::NowcastForecast{T}) where {T}
    v = f.values
    if f.target_var !== nothing
        _estimation_header(io, "Nowcast Forecast",
                           Pair["Horizons" => f.h],
                           Pair["Target variable" => f.target_var])
        _forecast_horizon_table(io, "Forecast Path", 1:length(v), v;
                                point_label="Value", digits=4)
    else
        hh, N = size(v)
        labels = f.varnames === nothing ? ["y$j" for j in 1:N] : f.varnames
        _estimation_header(io, "Nowcast Forecast",
                           Pair["Horizons" => hh],
                           Pair["Variables" => N])
        for j in 1:N
            _forecast_horizon_table(io, "Forecast Path — $(labels[j])",
                                    1:hh, @view(v[:, j]);
                                    point_label="Value", digits=4)
        end
    end
end

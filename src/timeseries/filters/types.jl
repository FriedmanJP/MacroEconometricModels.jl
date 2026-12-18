# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions for time series filter results.

All filter result types inherit from `AbstractFilterResult` (defined in `core/types.jl`).
Provides unified accessors `trend()` and `cycle()` for trend-cycle decomposition results.
"""

# =============================================================================
# HP Filter Result
# =============================================================================

"""
    HPFilterResult{T} <: AbstractFilterResult

Result of the Hodrick-Prescott filter (Hodrick & Prescott 1997).

# Fields
- `trend::Vector{T}`: Estimated trend component (length T_obs)
- `cycle::Vector{T}`: Cyclical component y - trend (length T_obs)
- `lambda::T`: Smoothing parameter used
- `T_obs::Int`: Number of observations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct HPFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    cycle::Vector{T}
    lambda::T
    T_obs::Int
    dates::Union{Nothing,Vector{String}}
end

HPFilterResult{T}(trend, cycle, lambda, T_obs) where {T<:AbstractFloat} =
    HPFilterResult{T}(trend, cycle, lambda, T_obs, nothing)
HPFilterResult(trend::Vector{T}, cycle::Vector{T}, lambda::T, T_obs::Int) where {T<:AbstractFloat} =
    HPFilterResult{T}(trend, cycle, lambda, T_obs, nothing)

# =============================================================================
# Hamilton Filter Result
# =============================================================================

"""
    HamiltonFilterResult{T} <: AbstractFilterResult

Result of the Hamilton (2018) regression filter.

Regresses ``y_{t+h}`` on ``[1, y_t, y_{t-1}, \\ldots, y_{t-p+1}]``.
Residuals are the cyclical component; fitted values are the trend.

# Fields
- `trend::Vector{T}`: Fitted values (length `T_obs - h - p + 1`).
- `cycle::Vector{T}`: Residuals (length `T_obs - h - p + 1`).
- `beta::Vector{T}`: OLS coefficients `[intercept; lag coefficients]`.
- `h::Int`: Forecast horizon.
- `p::Int`: Number of lags.
- `T_obs::Int`: Original series length.
- `valid_range::UnitRange{Int}`: Indices into original series where results are valid.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# See Also
[`filter_hamilton`](@ref)
"""
struct HamiltonFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    cycle::Vector{T}
    beta::Vector{T}
    h::Int
    p::Int
    T_obs::Int
    valid_range::UnitRange{Int}
    dates::Union{Nothing,Vector{String}}
end

HamiltonFilterResult{T}(trend, cycle, beta, h, p, T_obs, valid_range) where {T<:AbstractFloat} =
    HamiltonFilterResult{T}(trend, cycle, beta, h, p, T_obs, valid_range, nothing)
HamiltonFilterResult(trend::Vector{T}, cycle::Vector{T}, beta::Vector{T}, h::Int, p::Int,
                     T_obs::Int, valid_range::UnitRange{Int}) where {T<:AbstractFloat} =
    HamiltonFilterResult{T}(trend, cycle, beta, h, p, T_obs, valid_range, nothing)

# =============================================================================
# Beveridge-Nelson Decomposition Result
# =============================================================================

"""
    BeveridgeNelsonFilterResult{T} <: AbstractFilterResult

Result of the Beveridge-Nelson (1981) trend-cycle decomposition.

Decomposes a unit-root process into a permanent (trend: random walk + drift) component
and a stationary transitory (cycle) component using the ARIMA or state-space representation.

# Fields
- `trend::Vector{T}`: Permanent (trend) component
- `cycle::Vector{T}`: Transitory (cycle) component
- `drift::T`: Estimated drift (mean of first differences)
- `long_run_multiplier::T`: Long-run multiplier psi(1) = 1 + sum(psi weights)
- `arima_order::Tuple{Int,Int,Int}`: (p, d, q) order used
- `T_obs::Int`: Number of observations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct BeveridgeNelsonFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    cycle::Vector{T}
    drift::T
    long_run_multiplier::T
    arima_order::Tuple{Int,Int,Int}
    T_obs::Int
    dates::Union{Nothing,Vector{String}}
end

BeveridgeNelsonFilterResult{T}(trend, cycle, drift, long_run_multiplier, arima_order, T_obs) where {T<:AbstractFloat} =
    BeveridgeNelsonFilterResult{T}(trend, cycle, drift, long_run_multiplier, arima_order, T_obs, nothing)
BeveridgeNelsonFilterResult(trend::Vector{T}, cycle::Vector{T}, drift::T, long_run_multiplier::T,
                            arima_order::Tuple{Int,Int,Int}, T_obs::Int) where {T<:AbstractFloat} =
    BeveridgeNelsonFilterResult{T}(trend, cycle, drift, long_run_multiplier, arima_order, T_obs, nothing)

# =============================================================================
# Baxter-King Band-Pass Filter Result
# =============================================================================

"""
    BaxterKingFilterResult{T} <: AbstractFilterResult

Result of the Baxter-King (1999) band-pass filter.

Isolates cyclical fluctuations in a specified frequency band while removing
both low-frequency trend and high-frequency noise.

# Fields
- `cycle::Vector{T}`: Band-pass filtered component (length T_obs - 2K)
- `trend::Vector{T}`: Residual trend y - cycle (length T_obs - 2K)
- `weights::Vector{T}`: Symmetric filter weights [a_0, a_1, ..., a_K]
- `pl::Int`: Lower period bound (e.g., 6 quarters)
- `pu::Int`: Upper period bound (e.g., 32 quarters)
- `K::Int`: Truncation length (observations lost at each end)
- `T_obs::Int`: Original series length
- `valid_range::UnitRange{Int}`: Indices into original series where results are valid
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct BaxterKingFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    cycle::Vector{T}
    trend::Vector{T}
    weights::Vector{T}
    pl::Int
    pu::Int
    K::Int
    T_obs::Int
    valid_range::UnitRange{Int}
    dates::Union{Nothing,Vector{String}}
end

BaxterKingFilterResult{T}(cycle, trend, weights, pl, pu, K, T_obs, valid_range) where {T<:AbstractFloat} =
    BaxterKingFilterResult{T}(cycle, trend, weights, pl, pu, K, T_obs, valid_range, nothing)
BaxterKingFilterResult(cycle::Vector{T}, trend::Vector{T}, weights::Vector{T}, pl::Int, pu::Int,
                       K::Int, T_obs::Int, valid_range::UnitRange{Int}) where {T<:AbstractFloat} =
    BaxterKingFilterResult{T}(cycle, trend, weights, pl, pu, K, T_obs, valid_range, nothing)

# =============================================================================
# Boosted HP Filter Result
# =============================================================================

"""
    BoostedHPFilterResult{T} <: AbstractFilterResult

Result of the boosted HP filter (Phillips & Shi 2021).

Iteratively re-applies the HP filter to the cyclical component until a stopping
criterion is met, improving trend estimation by removing remaining unit root behavior.

# Fields
- `trend::Vector{T}`: Final trend estimate (length T_obs)
- `cycle::Vector{T}`: Final cyclical component (length T_obs)
- `lambda::T`: Smoothing parameter used
- `iterations::Int`: Number of boosting iterations performed
- `stopping::Symbol`: Stopping criterion used (`:adf`, `:bic`, or `:fixed`)
- `bic_path::Vector{T}`: BIC value at each iteration
- `adf_pvalues::Vector{T}`: ADF p-values at each iteration
- `T_obs::Int`: Number of observations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct BoostedHPFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    cycle::Vector{T}
    lambda::T
    iterations::Int
    stopping::Symbol
    bic_path::Vector{T}
    adf_pvalues::Vector{T}
    T_obs::Int
    dates::Union{Nothing,Vector{String}}
end

BoostedHPFilterResult{T}(trend, cycle, lambda, iterations, stopping, bic_path, adf_pvalues, T_obs) where {T<:AbstractFloat} =
    BoostedHPFilterResult{T}(trend, cycle, lambda, iterations, stopping, bic_path, adf_pvalues, T_obs, nothing)
BoostedHPFilterResult(trend::Vector{T}, cycle::Vector{T}, lambda::T, iterations::Int,
                      stopping::Symbol, bic_path::Vector{T}, adf_pvalues::Vector{T}, T_obs::Int) where {T<:AbstractFloat} =
    BoostedHPFilterResult{T}(trend, cycle, lambda, iterations, stopping, bic_path, adf_pvalues, T_obs, nothing)

# =============================================================================
# Ideal Band-Pass Filter Result (API-02 / #1024)
# =============================================================================

"""
    BandpassFilterResult{T} <: AbstractFilterResult

Result of the frequency-domain ideal (brick-wall) band-pass filter ([`filter_bandpass`](@ref)).

# Fields
- `trend::Vector{T}`: Residual trend component `y - cycle` (length `T_obs`)
- `cycle::Vector{T}`: Band-pass filtered cyclical component (length `T_obs`)
- `f_low::T`: Lower cutoff frequency in radians (`∈ [0, π)`)
- `f_high::T`: Upper cutoff frequency in radians (`∈ (f_low, π]`)
- `T_obs::Int`: Number of observations
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct BandpassFilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    cycle::Vector{T}
    f_low::T
    f_high::T
    T_obs::Int
    dates::Union{Nothing,Vector{String}}
end

BandpassFilterResult{T}(trend, cycle, f_low, f_high, T_obs) where {T<:AbstractFloat} =
    BandpassFilterResult{T}(trend, cycle, f_low, f_high, T_obs, nothing)
BandpassFilterResult(trend::Vector{T}, cycle::Vector{T}, f_low::T, f_high::T, T_obs::Int) where {T<:AbstractFloat} =
    BandpassFilterResult{T}(trend, cycle, f_low, f_high, T_obs, nothing)

# =============================================================================
# X-13ARIMA-SEATS Seasonal Adjustment Result
# =============================================================================

"""
    X13FilterResult{T} <: AbstractFilterResult

Result of X-13ARIMA-SEATS seasonal adjustment (US Census Bureau).

Decomposes a time series into trend, seasonal, and irregular components using
both X-11 (iterative moving average) and SEATS (spectral decomposition) methods.

# Fields
- `trend::Vector{T}`: Trend-cycle component
- `seasonal::Vector{T}`: Seasonal component
- `irregular::Vector{T}`: Irregular component
- `adjusted::Vector{T}`: Seasonally adjusted series (trend + irregular)
- `original::Vector{T}`: Original input series
- `method::Symbol`: Decomposition method used (`:x11` or `:seats`)
- `arima_order::NTuple{6,Int}`: Fitted (p,d,q,P,D,Q) ARIMA specification
- `frequency::Int`: Seasonal frequency (4 or 12)
- `transform::Symbol`: Transformation applied (`:log` or `:none`)
- `sigma2::T`: Innovation variance
- `aic::T`: Akaike information criterion
- `n_outliers::Int`: Number of detected outliers
- `T_obs::Int`: Number of observations
- `dates::Union{Nothing,Vector{String}}`: Optional date labels aligned with `original` (`nothing` when not supplied)
"""
struct X13FilterResult{T<:AbstractFloat} <: AbstractFilterResult
    trend::Vector{T}
    seasonal::Vector{T}
    irregular::Vector{T}
    adjusted::Vector{T}
    original::Vector{T}
    method::Symbol
    arima_order::NTuple{6,Int}
    frequency::Int
    transform::Symbol
    sigma2::T
    aic::T
    n_outliers::Int
    T_obs::Int
    dates::Union{Nothing,Vector{String}}
end

X13FilterResult{T}(trend, seasonal, irregular, adjusted, original, method,
                   arima_order, frequency, transform, sigma2, aic, n_outliers, T_obs) where {T} =
    X13FilterResult{T}(trend, seasonal, irregular, adjusted, original, method,
                       arima_order, frequency, transform, sigma2, aic, n_outliers, T_obs, nothing)

X13FilterResult(trend::Vector{T}, seasonal::Vector{T}, irregular::Vector{T}, adjusted::Vector{T},
                original::Vector{T}, method::Symbol, arima_order::NTuple{6,Int}, frequency::Int,
                transform::Symbol, sigma2::T, aic::T, n_outliers::Int, T_obs::Int) where {T<:AbstractFloat} =
    X13FilterResult{T}(trend, seasonal, irregular, adjusted, original, method,
                       arima_order, frequency, transform, sigma2, aic, n_outliers, T_obs, nothing)

# =============================================================================
# Unified Accessors
# =============================================================================

"""
    trend(result::AbstractFilterResult) -> Vector

Extract the estimated trend (or trend-cycle) component from any univariate filter result.

# Arguments
- `result::AbstractFilterResult`: Filter result returned by [`filter_hp`](@ref),
  [`filter_boosted_hp`](@ref), [`filter_hamilton`](@ref), [`filter_beveridge_nelson`](@ref),
  [`filter_baxter_king`](@ref), [`filter_bandpass`](@ref), or [`filter_x13`](@ref).

# Returns
- `Vector{T}`: Estimated trend series.

# See Also
[`cycle`](@ref), [`seasonal`](@ref), [`adjusted`](@ref)
"""
trend(r::HPFilterResult) = r.trend
trend(r::HamiltonFilterResult) = r.trend
trend(r::BeveridgeNelsonFilterResult) = r.trend
trend(r::BaxterKingFilterResult) = r.trend
trend(r::BoostedHPFilterResult) = r.trend
trend(r::X13FilterResult) = r.trend
trend(r::BandpassFilterResult) = r.trend

"""
    cycle(result::AbstractFilterResult) -> Vector

Extract the estimated cyclical (or irregular for [`X13FilterResult`](@ref)) component
from any univariate filter result.

# Arguments
- `result::AbstractFilterResult`: Filter result returned by [`filter_hp`](@ref),
  [`filter_boosted_hp`](@ref), [`filter_hamilton`](@ref), [`filter_beveridge_nelson`](@ref),
  [`filter_baxter_king`](@ref), [`filter_bandpass`](@ref), or [`filter_x13`](@ref).

# Returns
- `Vector{T}`: Estimated cyclical component (`r.irregular` for [`X13FilterResult`](@ref)).

# See Also
[`trend`](@ref), [`seasonal`](@ref), [`adjusted`](@ref)
"""
cycle(r::HPFilterResult) = r.cycle
cycle(r::HamiltonFilterResult) = r.cycle
cycle(r::BeveridgeNelsonFilterResult) = r.cycle
cycle(r::BaxterKingFilterResult) = r.cycle
cycle(r::BoostedHPFilterResult) = r.cycle
cycle(r::X13FilterResult) = r.irregular
cycle(r::BandpassFilterResult) = r.cycle

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, r::HPFilterResult)
    data = Any[
        "Observations"  r.T_obs;
        "Lambda"        _fmt(r.lambda; digits=1);
        "Trend mean"    _fmt(mean(r.trend));
        "Cycle std"     _fmt(std(r.cycle))
    ]
    _pretty_table(io, data;
        title = "Hodrick-Prescott Filter",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::HamiltonFilterResult)
    data = Any[
        "Observations (original)"  r.T_obs;
        "Observations (effective)" length(r.cycle);
        "Horizon (h)"              r.h;
        "Lags (p)"                 r.p;
        "Valid range"              "$(r.valid_range.start):$(r.valid_range.stop)";
        "Cycle std"                _fmt(std(r.cycle))
    ]
    _pretty_table(io, data;
        title = "Hamilton (2018) Filter",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::BeveridgeNelsonFilterResult)
    p, d, q = r.arima_order
    data = Any[
        "Observations"         r.T_obs;
        "ARIMA order"          "($p,$d,$q)";
        "Drift"                _fmt(r.drift);
        "Long-run multiplier"  _fmt(r.long_run_multiplier);
        "Cycle std"            _fmt(std(r.cycle))
    ]
    _pretty_table(io, data;
        title = "Beveridge-Nelson Decomposition",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
    if p == 0 && q == 0
        println(io, "Note: auto-selected ARMA(0,0) — the series is a random walk with drift; " *
                    "the transitory (cyclical) component is identically zero.")   # (K03/T174)
    end
end

function Base.show(io::IO, r::BaxterKingFilterResult)
    data = Any[
        "Observations (original)"  r.T_obs;
        "Observations (filtered)"  length(r.cycle);
        "Period band"              "[$(r.pl), $(r.pu)]";
        "Truncation (K)"           r.K;
        "Obs. lost"                2 * r.K;
        "Valid range"              "$(r.valid_range.start):$(r.valid_range.stop)";
        "Cycle std"                _fmt(std(r.cycle))
    ]
    _pretty_table(io, data;
        title = "Baxter-King Band-Pass Filter",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::BoostedHPFilterResult)
    data = Any[
        "Observations"  r.T_obs;
        "Lambda"        _fmt(r.lambda; digits=1);
        "Iterations"    r.iterations;
        "Stopping"      string(r.stopping);
        "Cycle std"     _fmt(std(r.cycle))
    ]
    _pretty_table(io, data;
        title = "Boosted HP Filter (Phillips & Shi 2021)",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::BandpassFilterResult)
    data = Any[
        "Observations"   r.T_obs;
        "Low cutoff ω"   _fmt(r.f_low; digits=4);
        "High cutoff ω"  _fmt(r.f_high; digits=4);
        "Trend mean"     _fmt(mean(r.trend));
        "Cycle std"      _fmt(std(r.cycle))
    ]
    _pretty_table(io, data;
        title = "Ideal Band-Pass Filter",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
end

function Base.show(io::IO, r::X13FilterResult)
    p, d, q, P, D, Q = r.arima_order
    data = Any[
        "Observations"   r.T_obs;
        "Frequency"      r.frequency;
        "Method"         string(r.method);
        "Transform"      string(r.transform);
        "ARIMA"          "($p,$d,$q)($P,$D,$Q)_$(r.frequency)";
        "σ²"             _fmt(r.sigma2);
        "AIC"            _fmt(r.aic; digits=2);
        "Outliers"       r.n_outliers;
        "Seasonal std"   _fmt(std(r.seasonal));
        "Irregular std"  _fmt(std(r.irregular))
    ]
    _pretty_table(io, data;
        title = "X-13ARIMA-SEATS Seasonal Adjustment",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )
end

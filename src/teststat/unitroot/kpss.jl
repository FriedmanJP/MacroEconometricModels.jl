# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
KPSS stationarity test.
"""


"""
    test_kpss(y; trend=:constant, bandwidth=:auto) -> KPSSResult

Kwiatkowski-Phillips-Schmidt-Shin test for stationarity.

Tests H₀: y is stationary against H₁: y has a unit root.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification — `:constant` (level stationarity) or `:trend` (trend stationarity)
- `bandwidth::Union{Int,Symbol}=:auto`: Bartlett kernel bandwidth, or `:auto` for Schwert/Newey-West `floor(Int, 4*(n/100)^(2/9))` selection

# Returns
`KPSSResult` containing test statistic, p-value, critical values, etc.

# Examples
```julia
y = randn(200)  # Stationary series
result = test_kpss(y)
result.pvalue > 0.05  # Should fail to reject H₀ (stationarity)
```

# References
- Kwiatkowski, D., Phillips, P. C., Schmidt, P., & Shin, Y. (1992). Testing
  the null hypothesis of stationarity against the alternative of a unit root.
  Journal of Econometrics, 54(1-3), 159-178.
"""
function test_kpss(y::AbstractVector{T};
                   trend::Symbol=:constant,
                   bandwidth::Union{Int,Symbol}=:auto) where {T<:AbstractFloat}

    trend ∈ (:constant, :trend) ||
        throw(ArgumentError("trend must be :constant or :trend; got :$trend"))
    regression = trend

    n = length(y)
    n < 10 && throw(ArgumentError("Time series too short (n=$n), need at least 10 observations"))
    _validate_data(y, "y")
    _validate_nonconstant_series(y, "kpss_test")

    # Detrend the series
    if regression == :constant
        resid = y .- mean(y)
    else  # :trend
        t = T.(1:n)
        X = hcat(ones(T, n), t)
        B = _singular_guard(() -> X \ y, X, "kpss_test",
                            "detrending design matrix is singular")
        resid = y - X * B
    end

    # Compute partial sums
    S = cumsum(resid)

    # Determine bandwidth (Schwert / Newey-West O(n^{2/9}) plug-in; avoids O(n) collapse)
    bw = if bandwidth isa Symbol
        bandwidth === :auto ||
            throw(ArgumentError("bandwidth must be :auto or a non-negative integer; got :$bandwidth"))
        floor(Int, 4 * (n / 100)^(2 / 9))
    else
        (0 <= bandwidth < n) ||
            throw(ArgumentError("bandwidth must satisfy 0 <= bandwidth < n; got $bandwidth"))
        Int(bandwidth)
    end

    # Long-run variance estimate
    lrv = _long_run_variance(resid, bw)

    # KPSS statistic
    stat = sum(S.^2) / (n^2 * lrv)

    # Critical values and p-value
    cv = Dict{Int,T}(k => T(v) for (k, v) in KPSS_CRITICAL_VALUES[regression])
    pval = kpss_pvalue(stat, regression)

    KPSSResult(stat, pval, regression, cv, bw, n)
end

test_kpss(y::AbstractVector; kwargs...) = test_kpss(Float64.(y); kwargs...)
